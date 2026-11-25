"""Utilities for optimizing datasets with litdata."""

from pathlib import Path
from typing import Any

from litdata import optimize


def optimize_dataset(
    dataset: Any,
    output_dir: str,
    chunk_size: int = 100,
    num_workers: int | None = None,
    overwrite: bool = False,
) -> None:
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")

    if not overwrite and (Path(output_dir) / "index.json").is_file():
        return

    optimize(
        fn=dataset.__getitem__,
        inputs=list(range(len(dataset))),
        output_dir=output_dir,
        chunk_size=chunk_size,
        num_workers=num_workers,
        mode="overwrite" if overwrite else None,
        use_checkpoint=False,
    )
