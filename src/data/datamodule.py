"""LightningDataModules for standard and litdata-optimized EuroSAT datasets."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
from lightning import LightningDataModule
from litdata import StreamingDataLoader, StreamingDataset, train_test_split
from torch.utils.data import DataLoader, Dataset, Subset, default_collate

from src.data.components.dataset import EuroSATDataset, pre_download_dataset
from src.data.components.optimize import optimize_dataset
from src.data.components.transforms import (
    IMAGE_MODES,
    build_eval_transforms,
    build_train_transforms,
)


def _validate_split(
    train_valid_test_split: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    ratios = tuple(float(value) for value in train_valid_test_split)
    if len(ratios) != 3:
        raise ValueError("train_valid_test_split must contain exactly three values.")
    if any(value < 0 or value > 1 for value in ratios):
        raise ValueError("Each split value must be between 0 and 1.")
    if not math.isclose(sum(ratios), 1.0):
        raise ValueError("Split values must sum to 1.")
    if sum(1 for value in ratios if value > 0) < 2:
        raise ValueError("At least two split values must be > 0.")
    return ratios


def _validated_target_size(image_mode: str) -> int:
    if image_mode not in IMAGE_MODES:
        raise ValueError(
            f"Unknown image_mode {image_mode!r} - expected one of " f"{sorted(IMAGE_MODES)}"
        )
    return IMAGE_MODES[image_mode]


def _split_indices(
    length: int, ratios: Tuple[float, float, float], seed: int
) -> Tuple[list[int], list[int], list[int]]:
    permutation = torch.randperm(length, generator=torch.Generator().manual_seed(seed)).tolist()
    nonzero = [(idx, ratio) for idx, ratio in enumerate(ratios) if ratio > 0]
    if len(nonzero) == 3:
        counts = [int(ratio * length) for ratio in ratios]
        counts[-1] += length - sum(counts)
        chunks = []
        cursor = 0
        for count in counts:
            chunks.append(permutation[cursor : cursor + count])
            cursor += count
        return chunks[0], chunks[1], chunks[2]

    total = sum(ratio for _, ratio in nonzero)
    counts = [int(ratio / total * length) for _, ratio in nonzero]
    counts[-1] += length - sum(counts)
    chunks = []
    cursor = 0
    for count in counts:
        chunks.append(permutation[cursor : cursor + count])
        cursor += count
    mapped = {idx: chunk for (idx, _), chunk in zip(nonzero, chunks)}
    fallback = chunks[-1]
    return mapped.get(0, fallback), mapped.get(1, fallback), mapped.get(2, fallback)


class TransformCollator:
    """Apply an injected transform to dict samples at collate time."""

    def __init__(self, transform: Any, return_labels: bool = True) -> None:
        self.transform = transform
        self.return_labels = return_labels

    @staticmethod
    def _to_rgb(image: torch.Tensor) -> torch.Tensor:
        image = image.float()
        if image.ndim == 2:
            image = image.unsqueeze(0).repeat(3, 1, 1)
        return image

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        samples: list[dict[str, torch.Tensor]] = []
        for sample in batch:
            item: dict[str, torch.Tensor] = {
                "image": self.transform(self._to_rgb(sample["image"]))
            }
            if self.return_labels and "label" in sample:
                item["label"] = torch.as_tensor(sample["label"], dtype=torch.long)
            samples.append(item)
        return default_collate(samples)


class _EuroSATBaseDataModule(LightningDataModule):
    NUM_CLASSES = 10

    def __init__(
        self,
        train_valid_test_split: Tuple[float, float, float],
        batch_size: int,
        num_workers: int,
        pin_memory: bool,
        seed: int,
        image_mode: str,
        return_labels: bool,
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

    def setup(self, stage: Optional[str] = None) -> EuroSATDataset:
        """Validate batching and load dataset metadata."""
        self._validate_trainer_batch_size()
        metadata = EuroSATDataset(root=self.hparams.root, download=False)
        self.classes = metadata.classes
        self.id_to_class = metadata.id_to_class
        self.class_to_id = metadata.class_to_id
        return metadata

    def _validate_trainer_batch_size(self) -> None:
        if self.trainer is None:
            return
        world_size = self.trainer.world_size
        if self.hparams.batch_size % world_size != 0:
            raise RuntimeError(
                f"Batch size ({self.hparams.batch_size}) is not divisible by "
                f"the number of devices ({world_size})."
            )
        self.batch_size_per_device = self.hparams.batch_size // world_size

    def _loader_kwargs(self, collate_fn: Any) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {"collate_fn": collate_fn}
        if self.hparams.num_workers > 0 and self.hparams.prefetch_factor is not None:
            kwargs["prefetch_factor"] = self.hparams.prefetch_factor
        return kwargs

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

    def teardown(self, stage: Optional[str] = None) -> None:
        """Clean up after fit, validate, test or predict."""

    def state_dict(self) -> Dict[Any, Any]:
        """Return the datamodule state to save in checkpoints."""
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Restore the datamodule state from a checkpoint."""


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
        return_labels: bool = True,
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
            return_labels,
            augment,
            normalize,
            prefetch_factor,
        )
        train_valid_test_split = self.split_ratios
        self.save_hyperparameters(logger=False)

    def setup(self, stage: Optional[str] = None) -> None:
        """Load datasets and build deterministic splits with injected transforms."""
        if self.data_train is not None:
            return
        metadata = super().setup(stage)

        indices = _split_indices(
            len(metadata), self.hparams.train_valid_test_split, self.hparams.seed
        )
        train_dataset = EuroSATDataset(
            root=self.hparams.root,
            download=False,
            transform=self.train_transform,
            return_labels=self.hparams.return_labels,
        )
        eval_dataset = EuroSATDataset(
            root=self.hparams.root,
            download=False,
            transform=self.eval_transform,
            return_labels=self.hparams.return_labels,
        )
        self.data_train = Subset(train_dataset, indices[0])
        self.data_valid = Subset(eval_dataset, indices[1])
        self.data_test = Subset(eval_dataset, indices[2])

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
            **self._loader_kwargs(collate_fn),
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
        return_labels: bool = True,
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
            return_labels,
            augment,
            normalize,
            prefetch_factor,
        )
        train_valid_test_split = self.split_ratios
        self.save_hyperparameters(logger=False)

        self.collate_fn = collate_fn
        self.train_collate_fn = TransformCollator(
            self.train_transform, return_labels=return_labels
        )
        self.eval_collate_fn = TransformCollator(self.eval_transform, return_labels=return_labels)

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
        if self.data_train is not None:
            return
        super().setup(stage)

        dataset = StreamingDataset(
            input_dir=self.hparams.optimized_dir,
            shuffle=False,
            seed=self.hparams.seed,
        )
        splits = list(self.hparams.train_valid_test_split)
        nonzero = [(idx, ratio) for idx, ratio in enumerate(splits) if ratio > 0]
        if len(nonzero) == 3:
            self.data_train, self.data_valid, self.data_test = train_test_split(
                dataset, splits, seed=self.hparams.seed, shuffle=True
            )
        else:
            idx_a, ratio_a = nonzero[0]
            idx_b, ratio_b = nonzero[1]
            ds_a, ds_b = train_test_split(
                dataset, [ratio_a, ratio_b], seed=self.hparams.seed, shuffle=True
            )
            mapped = {idx_a: ds_a, idx_b: ds_b}
            fallback = ds_b
            self.data_train = mapped.get(0, fallback)
            self.data_valid = mapped.get(1, fallback)
            self.data_test = mapped.get(2, fallback)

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
            **self._loader_kwargs(self.collate_fn or collate_fn),
        )
