"""Utilities for optimizing the satellite dataset with litdata."""

import json
from pathlib import Path

from litdata import optimize

from src.data.components.dataset import ROOT, EuroSATDataset

DEFAULT_OUTPUT_DIR = str(Path(ROOT) / "eurosat_opt")


def optimize_dataset(
    root: str = ROOT,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    chunk_size: int = 100,
    num_workers: int | None = None,
) -> None:
    """Optimize the downloaded satellite dataset into litdata chunks.

    Interrupted optimization runs are resumed automatically from litdata checkpoints.

    :param root: Root directory containing the downloaded dataset.
    :param output_dir: Directory where the optimized dataset is stored.
    :param chunk_size: Maximum number of samples stored in each chunk.
    :param num_workers: Number of workers used by litdata.
    :param overwrite: Whether to overwrite an existing optimized dataset and its checkpoints.
    :raises ValueError: If ``chunk_size`` is not positive.
    :raises RuntimeError: If existing checkpoints are unreadable or incompatible.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")

    output_path = Path(output_dir)

    dataset = EuroSATDataset(root=root, download=False)
    optimize(
        fn=dataset.__getitem__,
        inputs=list(range(len(dataset))),
        output_dir=str(output_path),
        chunk_size=chunk_size,
        num_workers=num_workers,
        use_checkpoint=True,
    )
