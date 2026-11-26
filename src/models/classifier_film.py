"""ViT classifier with FiLM modulation of LayerNorm outputs."""

from __future__ import annotations

from typing import Any

import torch
from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig
from torch import nn

from src.models.classifier import HFViTClassificationModule
from src.models.components.film import FilmLN
from src.models.components.film_conv_query import ConvFilmQueryNet


class HFViTClassificationFilmModule(HFViTClassificationModule):
    """Fine-tune an HF ViT classifier with image-conditioned FiLM modulation."""

    def __init__(
        self,
        film_query: dict[str, Any] | None = None,
        film: dict[str, Any] | None = None,
        film_lr: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.save_hyperparameters(
            {"film_query": film_query, "film": film, "film_lr": film_lr}, logger=False
        )

        film_cfg = dict(film or {})
        self.film_enabled = bool(film_cfg.pop("enabled", True))
        self.film_lr = film_lr
        self._film_mods: tuple[torch.Tensor, torch.Tensor] | None = None
        self._hooks: list[Any] = []

        if not self.film_enabled:
            return

        query_cfg = dict(film_query or {})
        self.query_net = ConvFilmQueryNet(**query_cfg)
        self.film_ln = FilmLN(
            query_dim=self.query_net.query_dim,
            d_model=int(self.model.config.hidden_size),
            num_layers=int(self.model.config.num_hidden_layers),
            **film_cfg,
        )
        self._register_hooks()

    def _layers(self) -> Any:
        vit = getattr(self.model, "vit", self.model)
        layers = getattr(vit, "layers", None)
        if layers is not None:
            return layers
        encoder = getattr(vit, "encoder", None)
        if encoder is not None:
            layers = getattr(encoder, "layer", None)
            if layers is not None:
                return layers
            layers = getattr(encoder, "layers", None)
            if layers is not None:
                return layers
        layers = getattr(vit, "layer", None)
        if layers is not None:
            return layers
        raise RuntimeError("Could not resolve transformer layers for FiLM hooks")

    def _register_hooks(self) -> None:
        for block_idx, layer in enumerate(self._layers()):
            for name in ("layernorm_before", "layernorm_after"):
                layer_norm = getattr(layer, name, None)
                if layer_norm is not None:
                    self._hooks.append(layer_norm.register_forward_hook(self._hook(block_idx)))
        if not self._hooks:
            raise RuntimeError("No LayerNorm modules found for FiLM hooks")

    def _hook(self, block_idx: int) -> Any:
        def hook(module: nn.Module, args: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
            if self._film_mods is None:
                return output
            gamma, beta = self._film_mods
            g = gamma[block_idx].unsqueeze(1)
            b = beta[block_idx].unsqueeze(1)
            if g.shape[0] != output.shape[0]:
                if output.shape[0] % g.shape[0] != 0:
                    raise RuntimeError("FiLM batch mismatch")
                repeat = output.shape[0] // g.shape[0]
                g = g.repeat(repeat, 1, 1)
                b = b.repeat(repeat, 1, 1)
            return output * g + b

        return hook

    def stage(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not self.film_enabled:
            return None
        query = self.query_net(pixel_values)
        self._film_mods = self.film_ln(query)
        return self._film_mods

    def clear(self) -> None:
        self._film_mods = None

    def forward(self, pixel_values: torch.Tensor) -> Any:
        if not self.film_enabled:
            return super().forward(pixel_values)
        try:
            self.stage(pixel_values)
            return super().forward(pixel_values)
        finally:
            self.clear()

    def setup(self, stage: str) -> None:
        if self.film_enabled and bool(self.hparams.get("compile")):
            raise RuntimeError("compile=True is incompatible with FiLM hooks")
        super().setup(stage)

    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        if self.film_lr is None or not self.film_enabled:
            return super().configure_optimizers()

        film_params = list(self.query_net.parameters()) + list(self.film_ln.parameters())
        film_ids = {id(param) for param in film_params}
        base_params = [
            param
            for param in self.parameters()
            if param.requires_grad and id(param) not in film_ids
        ]
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": base_params,
                    "lr": self.hparams.lr,
                    "weight_decay": self.hparams.weight_decay,
                },
                {
                    "params": film_params,
                    "lr": self.film_lr,
                    "weight_decay": self.hparams.weight_decay,
                },
            ],
            betas=tuple(self.hparams.betas),
            eps=self.hparams.eps,
        )
        scheduler = torch.optim.lr_scheduler.PolynomialLR(
            optimizer,
            total_iters=max(1, int(self.trainer.max_epochs)),
            power=1.0,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
