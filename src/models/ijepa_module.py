"""LightningModule for I-JEPA pretraining on satellite imagery."""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F
from lightning import LightningModule

from src.masks.components.block import BlockMaskGenerator
from src.models.components.backbone import load_ijepa_backbone
from src.models.components.ijepa_predictor import IJEPAEncoderPredictor


class IJEPALitModule(LightningModule):
    def __init__(
        self,
        model_id: str = "google/vit-base-patch16-224",
        pretrained: bool = True,
        image_size: int = 64,
        patch_size: int = 16,
        interpolate_pos_encoding: bool = True,
        predictor_embed_dim: int = 384,
        predictor_depth: int = 6,
        predictor_heads: int = 12,
        predictor_mlp_ratio: float = 4.0,
        ema_start: float = 0.996,
        ema_end: float = 1.0,
        ema_anneal_steps: int = 10000,
        encoder_lr: float = 1e-5,
        predictor_lr: float = 1e-4,
        weight_decay: float = 0.05,
        warmup_steps: int = 100,
        mask: dict[str, Any] | None = None,
        compile: bool = False,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)
        bundle = load_ijepa_backbone(model_id=model_id, pretrained=pretrained)
        self.encoder = bundle.encoder
        self.target_encoder = bundle.target_encoder
        self.embed_dim = bundle.embed_dim
        self.patch_size = patch_size
        self.image_size = image_size
        self.interpolate_pos_encoding = interpolate_pos_encoding

        self.predictor = IJEPAEncoderPredictor(
            embed_dim=self.embed_dim,
            predictor_embed_dim=predictor_embed_dim,
            depth=predictor_depth,
            num_heads=predictor_heads,
            mlp_ratio=predictor_mlp_ratio,
        )

        mask_cfg = dict(mask or {})
        self.mask_generator = BlockMaskGenerator(
            input_size=image_size,
            patch_size=patch_size,
            num_context_masks=int(mask_cfg.get("num_context_masks", 1)),
            num_target_masks=int(mask_cfg.get("num_target_masks", 4)),
            context_scale=tuple(mask_cfg.get("context_scale", [0.85, 1.0])),
            target_scale=tuple(mask_cfg.get("target_scale", [0.15, 0.2])),
            aspect_ratio=tuple(mask_cfg.get("aspect_ratio", [0.75, 1.5])),
            min_keep=int(mask_cfg.get("min_keep", 4)),
            allow_overlap=bool(mask_cfg.get("allow_overlap", False)),
        )

        self.ema_start = ema_start
        self.ema_end = ema_end
        self.ema_anneal_steps = max(1, ema_anneal_steps)
        self.encoder_lr = encoder_lr
        self.predictor_lr = predictor_lr
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.compile_model = compile
        self.automatic_optimization = True

    def setup(self, stage: str) -> None:
        if self.compile_model and stage == "fit":
            self.encoder = torch.compile(self.encoder)
            self.predictor = torch.compile(self.predictor)

    def _has_cls_token(self, encoder: Any) -> bool:
        return getattr(encoder.embeddings, "cls_token", None) is not None

    def _pos_embed(self, encoder: Any, h: int, w: int) -> torch.Tensor:
        emb = encoder.embeddings
        pos = emb.position_embeddings
        if self.interpolate_pos_encoding and hasattr(emb, "interpolate_pos_encoding"):
            n = (h // self.patch_size) * (w // self.patch_size)
            dummy_tokens = torch.zeros(
                1, n, pos.shape[-1], device=pos.device, dtype=pos.dtype
            )
            pos = emb.interpolate_pos_encoding(dummy_tokens, h, w)
        if (
            self._has_cls_token(encoder)
            and pos.shape[1] == (h // self.patch_size) * (w // self.patch_size) + 1
        ):
            pos = pos[:, 1:, :]
        return pos

    def _patch_tokens(
        self, encoder: Any, tokens: torch.Tensor, h: int, w: int
    ) -> torch.Tensor:
        n_patches = (h // self.patch_size) * (w // self.patch_size)
        if self._has_cls_token(encoder) and tokens.shape[1] == n_patches + 1:
            return tokens[:, 1:, :]
        return tokens

    def _encode_tokens(self, encoder: Any, pixel_values: torch.Tensor) -> torch.Tensor:
        out = encoder(
            pixel_values=pixel_values,
            interpolate_pos_encoding=self.interpolate_pos_encoding,
        )
        _, _, h, w = pixel_values.shape
        return self._patch_tokens(encoder, out.last_hidden_state, h, w)

    @torch.no_grad()
    def _encode_target(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.target_encoder(
            pixel_values=pixel_values,
            interpolate_pos_encoding=self.interpolate_pos_encoding,
        )
        _, _, h, w = pixel_values.shape
        return self._patch_tokens(self.target_encoder, out.last_hidden_state, h, w)

    def _gather(self, tokens: torch.Tensor, masks: list[torch.Tensor]) -> torch.Tensor:
        gathered = []
        for m in masks:
            idx = m.unsqueeze(-1).expand(-1, -1, tokens.size(-1))
            gathered.append(torch.gather(tokens, dim=1, index=idx))
        return torch.cat(gathered, dim=0)

    def _gather_pos(
        self, pos: torch.Tensor, masks: list[torch.Tensor], batch_size: int
    ) -> torch.Tensor:
        pos = pos.expand(batch_size, -1, -1)
        return self._gather(pos, masks)

    def forward_loss(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # 1) Sample block masks: context is visible to student, targets are prediction regions.
        images = batch["image"]
        b, _, h, w = images.shape
        masks = self.mask_generator(batch_size=b, device=images.device)

        # 2) Encode full image with student; encode same image with frozen EMA target (no grad).
        context_tokens = self._encode_tokens(self.encoder, images)
        target_tokens = self._encode_target(images)

        # 3) Gather masked patch tokens and their positional embeddings for predictor inputs.
        pos = self._pos_embed(self.encoder, h, w)
        ctx = self._gather(context_tokens, masks.context_masks)
        tgt = self._gather(target_tokens, masks.target_masks)
        ctx_pos = self._gather_pos(pos, masks.context_masks, b)
        tgt_pos = self._gather_pos(pos, masks.target_masks, b)

        # 4) Align context/target batch dims when mask counts differ (one context per target mask).
        if ctx.shape[0] != tgt.shape[0]:
            rep = tgt.shape[0] // ctx.shape[0]
            ctx = ctx.repeat_interleave(rep, dim=0)
            ctx_pos = ctx_pos.repeat_interleave(rep, dim=0)

        # 5) Predict target patch latents from context and compute latent regression loss.
        pred = self.predictor(ctx, ctx_pos, tgt_pos)
        loss = F.smooth_l1_loss(pred, tgt)
        latent_stats = {
            "pred_std": pred.detach().float().std(),
            "tgt_std": tgt.detach().float().std(),
        }
        return loss, latent_stats

    def training_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        loss, latent_stats = self.forward_loss(batch)
        bs = batch["image"].size(0)
        self.log(
            "train/loss",
            loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=bs,
        )
        self.log(
            "train/latent/pred_std",
            latent_stats["pred_std"],
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            batch_size=bs,
        )
        self.log(
            "train/latent/tgt_std",
            latent_stats["tgt_std"],
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            batch_size=bs,
        )
        return loss

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        loss, latent_stats = self.forward_loss(batch)
        bs = batch["image"].size(0)
        self.log(
            "val/loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=bs
        )
        self.log(
            "val/latent/pred_std",
            latent_stats["pred_std"],
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            batch_size=bs,
        )
        self.log(
            "val/latent/tgt_std",
            latent_stats["tgt_std"],
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            batch_size=bs,
        )

    def on_train_batch_end(self, outputs: Any, batch: Any, batch_idx: int) -> None:
        self._ema_update()

    @torch.no_grad()
    def _ema_update(self) -> None:
        m = self.ema_start + (self.ema_end - self.ema_start) * min(
            1.0, self.global_step / self.ema_anneal_steps
        )
        self.log("train/ema_momentum", m, on_step=True, on_epoch=False, prog_bar=False)
        student_params = dict(self.encoder.named_parameters())
        for name, p_t in self.target_encoder.named_parameters():
            p_s = student_params.get(name)
            if p_s is None or p_s.shape != p_t.shape:
                continue
            p_t.data.mul_(m).add_(p_s.data, alpha=1.0 - m)

    def configure_optimizers(self):
        encoder_params = [p for p in self.encoder.parameters() if p.requires_grad]
        predictor_params = [p for p in self.predictor.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(
            [
                {"params": encoder_params, "lr": self.encoder_lr},
                {"params": predictor_params, "lr": self.predictor_lr},
            ],
            weight_decay=self.weight_decay,
        )

        def lr_lambda(step: int) -> float:
            if step < self.warmup_steps:
                return float(step + 1) / float(max(1, self.warmup_steps))
            total = max(1, self.trainer.estimated_stepping_batches)
            progress = min(
                1.0, (step - self.warmup_steps) / max(1, total - self.warmup_steps)
            )
            return 0.5 * (1.0 + torch.cos(torch.tensor(progress * torch.pi)).item())

        sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sch, "interval": "step"},
        }
