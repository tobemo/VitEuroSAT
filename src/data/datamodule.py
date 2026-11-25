"""LightningDataModules for standard and litdata-optimized EuroSAT datasets."""

from __future__ import annotations

import math
from argparse import Namespace
from typing import Any, Dict, Optional, Tuple

import torch
from lightning import LightningDataModule
from litdata import StreamingDataLoader, StreamingDataset, train_test_split
from torch.utils.data import DataLoader, Dataset, default_collate, random_split

from src.data.components.dataset import EuroSATDataset, pre_download_dataset
from src.data.components.optimize import optimize_dataset
from src.data.components.transforms import (IMAGE_MODES, build_eval_transforms,
                                            build_train_transforms)


def _validate_split(
    train_valid_test_split: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    """Validate train valid test split ratios."""
    ratios = tuple(float(value) for value in train_valid_test_split)
    if len(ratios) != 3:
        raise ValueError("train_valid_test_split must contain exactly three values.")
    if any(value < 0 or value > 1 for value in ratios):
        raise ValueError("Each split value must be between 0 and 1.")
    total = math.fsum(ratios)
    if not math.isclose(total, 1.0):
        raise ValueError("Split values must sum to 1.")
    if sum(1 for value in ratios if value > 0) < 2:
        raise ValueError("At least two split values must be > 0.")
    normalized = [value / total for value in ratios]
    normalized[-1] = 1.0 - math.fsum(normalized[:-1])
    out = tuple(normalized)
    assert len(out) == 3
    return out


def _validated_target_size(image_mode: str) -> int:
    """Validate image resizing selector string."""
    if image_mode not in IMAGE_MODES:
        raise ValueError(
            f"Unknown image_mode {image_mode!r} - expected one of " f"{sorted(IMAGE_MODES)}"
        )
    return IMAGE_MODES[image_mode]


class TransformCollator:
    """Apply an injected transform to dict samples at collate time."""

    def __init__(self, transform: Any) -> None:
        self.transform = transform

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        assert len(batch) > 0
        assert 'image' in batch[0]
        assert 'label' in batch[0]
        _image = batch[0]['image']
        assert _image.ndim == 3, f"Expected [channels, height, width], got {_image.shape=}"
        samples: list[dict[str, torch.Tensor]] = []
        for sample in batch:
            item: dict[str, torch.Tensor] = {
                "image": self.transform(sample["image"]),
                "label": torch.as_tensor(sample["label"], dtype=torch.long),
            }
            samples.append(item)

        return default_collate(samples)


class _EuroSATBaseDataModule(LightningDataModule):
    hparams: Namespace  # type: ignore
    NUM_CLASSES = 10

    def __init__(
        self,
        train_valid_test_split: Tuple[float, float, float],
        batch_size: int,
        num_workers: int,
        pin_memory: bool,
        seed: int,
        image_mode: str,
        augment: bool,
        normalize: bool,
        prefetch_factor: int | None,
    ) -> None:
        super().__init__()
        self.split_ratios = _validate_split(train_valid_test_split)
        target_size = _validated_target_size(image_mode)

        self.classes: list[str] = []
        self.id_to_class: dict[int, str] = {}
        self.class_to_id: dict[str, int] = {}
        self.batch_size_per_device = batch_size
        self.data_train: Optional[Any] = None
        self.data_valid: Optional[Any] = None
        self.data_test: Optional[Any] = None

        self.train_transform = build_train_transforms(
            target_size, augment=augment, normalize=normalize
        )
        self.eval_transform = build_eval_transforms(target_size, normalize=normalize)
        self.train_collate_fn: Any = default_collate
        self.eval_collate_fn: Any = default_collate

    @property
    def num_classes(self) -> int:
        """Get the number of classes."""
        return len(self.classes) if self.classes else self.NUM_CLASSES

    def prepare_data(self) -> None:
        """Download the dataset in a single process."""
        pre_download_dataset(root=self.hparams.root)

    def _make_dataloader(self, dataset: Any, collate_fn: Any, shuffle: bool) -> Any:
        raise NotImplementedError

    def train_dataloader(self) -> Any:
        """Create and return the train dataloader."""
        return self._make_dataloader(self.data_train, self.train_collate_fn, shuffle=True)

    def val_dataloader(self) -> Any:
        """Create and return the validation dataloader."""
        return self._make_dataloader(self.data_valid, self.eval_collate_fn, shuffle=False)

    def test_dataloader(self) -> Any:
        """Create and return the test dataloader."""
        return self._make_dataloader(self.data_test, self.eval_collate_fn, shuffle=False)


class EuroSATDataModule(_EuroSATBaseDataModule):
    """LightningDataModule for the standard PyTorch EuroSAT dataset."""

    def __init__(
        self,
        root: str = "./storage",
        train_valid_test_split: Tuple[float, float, float] = (0.7, 0.15, 0.15),
        batch_size: int = 128,
        num_workers: int = 8,
        pin_memory: bool = True,
        seed: int = 42,
        image_mode: str = "rescaled",
        augment: bool = True,
        normalize: bool = True,
        prefetch_factor: int | None = 2,
    ) -> None:
        """Initialize a `EuroSATDataModule`."""
        super().__init__(
            train_valid_test_split,
            batch_size,
            num_workers,
            pin_memory,
            seed,
            image_mode,
            augment,
            normalize,
            prefetch_factor,
        )
        train_valid_test_split = self.split_ratios
        self.save_hyperparameters(logger=False)

        self.train_collate_fn = TransformCollator(self.train_transform)
        self.eval_collate_fn = TransformCollator(self.eval_transform)

    def setup(self, stage: Optional[str] = None) -> None:
        """Load the dataset and build deterministic splits."""
        dataset = EuroSATDataset(root=self.hparams.root, download=False)
        generator = torch.Generator().manual_seed(self.hparams.seed)
        self.data_train, self.data_valid, self.data_test = random_split(
            dataset,
            self.split_ratios,
            generator=generator,
        )

    def _make_dataloader(
        self, dataset: Dataset[Any], collate_fn: Any, shuffle: bool
    ) -> DataLoader:
        return DataLoader(
            dataset=dataset,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=shuffle,
            drop_last=False,
            collate_fn=collate_fn,
        )


class EuroSATOptimizedDataModule(_EuroSATBaseDataModule):
    """LightningDataModule for the litdata-optimized EuroSAT dataset."""

    def __init__(
        self,
        root: str = "./storage",
        optimized_dir: str = "./storage/eurosat_opt",
        train_valid_test_split: Tuple[float, float, float] = (0.7, 0.15, 0.15),
        batch_size: int = 128,
        num_workers: int = 8,
        pin_memory: bool = True,
        seed: int = 42,
        chunk_size: int = 100,
        overwrite: bool = False,
        collate_fn: Any = None,
        image_mode: str = "rescaled",
        augment: bool = True,
        normalize: bool = True,
        prefetch_factor: int | None = 2,
    ) -> None:
        """Initialize a `EuroSATOptimizedDataModule`."""
        super().__init__(
            train_valid_test_split,
            batch_size,
            num_workers,
            pin_memory,
            seed,
            image_mode,
            augment,
            normalize,
            prefetch_factor,
        )
        train_valid_test_split = self.split_ratios
        self.save_hyperparameters(logger=False)

        self.collate_fn = collate_fn
        self.train_collate_fn = TransformCollator(self.train_transform)
        self.eval_collate_fn = TransformCollator(self.eval_transform)

    def prepare_data(self) -> None:
        """Download and optimize the dataset in a single process."""
        dataset = EuroSATDataset(root=self.hparams.root, download=True)
        optimize_dataset(
            dataset=dataset,
            output_dir=self.hparams.optimized_dir,
            chunk_size=self.hparams.chunk_size,
            num_workers=self.hparams.num_workers,
            overwrite=self.hparams.overwrite,
        )

    def setup(self, stage: Optional[str] = None) -> None:
        """Load the optimized dataset and create deterministic splits."""
        dataset = StreamingDataset(
            input_dir=self.hparams.optimized_dir,
            shuffle=False,
            seed=self.hparams.seed,
        )
        self.data_train, self.data_valid, self.data_test = train_test_split(
            streaming_dataset=dataset,
            splits=list(self.split_ratios),
            seed=self.hparams.seed,
            shuffle=True,
        )

    def _make_dataloader(
        self,
        dataset: StreamingDataset,
        collate_fn: TransformCollator,
        shuffle: bool,
    ) -> StreamingDataLoader:
        return StreamingDataLoader(
            dataset=dataset,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=shuffle,
            drop_last=False,
            collate_fn=collate_fn,
        )
