"""Utilities for optimizing datasets with litdata."""

from collections.abc import Iterator
from typing import Any

from litdata import optimize


def iter_dataset(dataset: Any) -> Iterator[Any]:
    for idx in range(len(dataset)):
        yield dataset[idx]


def optimize_dataset(
    dataset: Any,
    output_dir: str,
    chunk_size: int = 100,
    num_workers: int | None = None,
    overwrite: bool = False,
) -> None:
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")

    optimize(
        fn=iter_dataset,
        inputs=[dataset],
        output_dir=output_dir,
        chunk_size=chunk_size,
        num_workers=num_workers,
        mode="overwrite" if overwrite else None,
        use_checkpoint=False,
    )
