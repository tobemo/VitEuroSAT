"""Transform builders for EuroSAT images."""

from __future__ import annotations

from typing import Any

from torchvision import transforms

from src.data.components.dataset import CM93_MEAN, CM93_STD

IMAGE_MODES = {"unscaled": 64, "rescaled": 224}  # data size, vit size


def _resize_ops(target_size: int, crop_size: int | None) -> list[Any]:
    if crop_size is None:
        return [transforms.Resize((target_size, target_size))]
    return [transforms.Resize(crop_size), transforms.CenterCrop(target_size)]


def _normalize_op(
    normalize: bool,
    mean: list[float] | None,
    std: list[float] | None,
) -> list[Any]:
    if not normalize:
        return []
    return [
        transforms.Normalize(
            mean=mean if mean is not None else CM93_MEAN,
            std=std if std is not None else CM93_STD,
        )
    ]


def build_train_transforms(
    target_size: int,
    *,
    augment: bool = True,
    normalize: bool = True,
    mean: list[float] | None = None,
    std: list[float] | None = None,
    crop_size: int | None = None,
) -> Any:
    """Build training transforms with optional random augmentation."""
    ops = _resize_ops(target_size, crop_size)
    if augment:
        ops.extend([transforms.RandomHorizontalFlip(0.5), transforms.RandomVerticalFlip(0.5)])
    ops.extend(_normalize_op(normalize, mean, std))
    return transforms.Compose(ops)


def build_eval_transforms(
    target_size: int,
    *,
    normalize: bool = True,
    mean: list[float] | None = None,
    std: list[float] | None = None,
    crop_size: int | None = None,
) -> Any:
    """Build deterministic evaluation transforms."""
    ops = _resize_ops(target_size, crop_size)
    ops.extend(_normalize_op(normalize, mean, std))
    return transforms.Compose(ops)
