from __future__ import annotations

from typing import Any, Literal

import torch
from lightning import LightningModule
from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig
from torch import nn
from torchmetrics import Accuracy, F1Score, MeanMetric, MetricCollection, Precision, Recall
from transformers import AutoConfig, AutoModelForImageClassification

_STAGES = ("train", "val", "test")
_METRIC_KEYS = {stage: f"stage_{stage}" for stage in _STAGES}


class HFViTClassificationModule(LightningModule):
    def __init__(
        self,
        model_id: str = "google/vit-base-patch16-224",
        num_classes: int = 10,
        pretrained: bool = True,
        id2label: dict[str, str] | None = None,
        label2id: dict[str, int] | None = None,
        lr: float = 3.0e-5,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1.0e-8,
        max_epochs: int = 20,
        init_from_checkpoint: str | None = None,
        compile: bool = False,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)
        if id2label is None and label2id is None:
            id2label = {i: f"LABEL_{i}" for i in range(num_classes)}
            label2id = {label: idx for idx, label in id2label.items()}
        elif id2label is None:
            id2label = {int(idx): str(label) for label, idx in label2id.items()}
        elif label2id is None:
            label2id = {str(label): int(idx) for idx, label in id2label.items()}

        # id-label
        id2label_int = {int(k): str(v) for k, v in id2label.items()}
        label2id_str = {str(k): int(v) for k, v in label2id.items()}

        # auto-load model using hugging face
        config = AutoConfig.from_pretrained(model_id)
        config.id2label = id2label_int
        config.label2id = label2id_str
        config.num_labels = num_classes
        if pretrained:
            self.model = AutoModelForImageClassification.from_pretrained(
                model_id,
                config=config,
                ignore_mismatched_sizes=True,
            )
        else:
            self.model = AutoModelForImageClassification.from_config(config)

        if init_from_checkpoint:
            self._init_from_checkpoint(init_from_checkpoint)

        self.compile_model = compile
        self.losses = nn.ModuleDict({_METRIC_KEYS[stage]: MeanMetric() for stage in _STAGES})
        self.step_metrics = nn.ModuleDict(
            {
                _METRIC_KEYS[stage]: MetricCollection(
                    {"acc": Accuracy(task="multiclass", num_classes=num_classes)},
                    prefix=f"{stage}/",
                )
                for stage in _STAGES
            }
        )
        self.epoch_metrics = nn.ModuleDict(
            {
                _METRIC_KEYS[stage]: MetricCollection(
                    {
                        "precision": Precision(
                            task="multiclass", num_classes=num_classes, average="weighted"
                        ),
                        "recall": Recall(
                            task="multiclass", num_classes=num_classes, average="weighted"
                        ),
                        "f1": F1Score(
                            task="multiclass", num_classes=num_classes, average="weighted"
                        ),
                        "f1_macro": F1Score(
                            task="multiclass", num_classes=num_classes, average="macro"
                        ),
                    },
                    prefix=f"{stage}/",
                )
                for stage in ("val", "test")
            }
        )

    def setup(self, stage: str) -> None:
        if self.compile_model and stage == "fit":
            self.model = torch.compile(self.model)

    def _init_from_checkpoint(self, path: str) -> None:
        """Map huggingfaces state dict to local model."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state = (
            checkpoint.get("state_dict", checkpoint)
            if isinstance(checkpoint, dict)
            else checkpoint
        )
        target_state = self.model.state_dict()
        loaded: dict[str, torch.Tensor] = {}
        for key, value in state.items():
            if key.startswith("encoder.vit."):
                new_key = key[len("encoder.") :]
            elif key.startswith("encoder."):
                new_key = f"vit.{key[len('encoder.') :]}"
            elif key.startswith("vit."):
                new_key = key
            else:
                continue
            expected = target_state.get(new_key)
            if expected is not None and expected.shape == value.shape:
                loaded[new_key] = value
        if not loaded:
            raise RuntimeError(f"No matching ViT weights found in checkpoint: {path}")
        self.model.load_state_dict(loaded, strict=False)

    def forward(self, pixel_values: torch.Tensor) -> Any:
        return self.model(pixel_values=pixel_values, interpolate_pos_encoding=True)

    def _shared_step(
        self, batch: dict[str, torch.Tensor], stage: Literal["train", "val", "test"]
    ) -> torch.Tensor:
        # forward and loss
        output = self(pixel_values=batch["image"])
        loss = torch.nn.functional.cross_entropy(output.logits, batch["label"])
        preds = output.logits.argmax(dim=-1)
        labels = batch["label"]

        # metrics
        key = _METRIC_KEYS[stage]
        self.losses[key].update(loss)
        self.step_metrics[key].update(preds=preds, target=labels)
        if key in self.epoch_metrics:
            self.epoch_metrics[key].update(preds=preds, target=labels)

        # logging
        self.log(f"{stage}/loss_step", loss.detach(), on_step=True, on_epoch=False)
        self.log(
            f"{stage}/acc_step",
            self.step_metrics[key]["acc"].compute(),
            on_step=True,
            on_epoch=False,
        )
        self.log(f"{stage}/loss", self.losses[key], on_step=False, on_epoch=True, prog_bar=True)
        self.log_dict(self.step_metrics[key], on_step=False, on_epoch=True, prog_bar=True)
        if key in self.epoch_metrics:
            self.log_dict(self.epoch_metrics[key], on_step=False, on_epoch=True)
        return loss

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, "train")

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        self._shared_step(batch, "val")

    def test_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        self._shared_step(batch, "test")

    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            betas=tuple(self.hparams.betas),
            eps=self.hparams.eps,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.PolynomialLR(
            optimizer,
            total_iters=max(1, int(self.hparams.max_epochs)),
            power=1.0,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
