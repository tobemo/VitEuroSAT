"""Backbone factory for HuggingFace vision transformer encoders."""

from __future__ import annotations

import copy
from dataclasses import dataclass

from transformers import AutoConfig, AutoModel


@dataclass
class BackboneBundle:
    encoder: object
    target_encoder: object | None
    embed_dim: int
    patch_size: int
    image_size: int


def load_ijepa_backbone(
    model_id: str = "google/vit-base-patch16-224",
    pretrained: bool = True,
    with_target: bool = True,
) -> BackboneBundle:
    config = AutoConfig.from_pretrained(model_id)
    if pretrained:
        encoder = AutoModel.from_pretrained(model_id, config=config)
    else:
        encoder = AutoModel.from_config(config)

    target = copy.deepcopy(encoder) if with_target else None
    if target is not None:
        for p in target.parameters():
            p.requires_grad = False

    base = encoder.encoder if hasattr(encoder, "encoder") else encoder
    cfg = base.config if hasattr(base, "config") else encoder.config
    image_size = cfg.image_size[0] if isinstance(cfg.image_size, (tuple, list)) else cfg.image_size
    patch_size = cfg.patch_size[0] if isinstance(cfg.patch_size, (tuple, list)) else cfg.patch_size
    return BackboneBundle(
        encoder=encoder,
        target_encoder=target,
        embed_dim=int(cfg.hidden_size),
        patch_size=int(patch_size),
        image_size=int(image_size),
    )
