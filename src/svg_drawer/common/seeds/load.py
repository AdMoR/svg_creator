"""Read SVG-Stack rows (columns: Filename, Svg; no licence column). Plain (non-streaming) load_dataset:
downloads the parquet shards once into the HF cache, then globally shuffles with a fixed seed."""
from __future__ import annotations

from collections.abc import Iterator


def stream_svgstack(dataset: str, shuffle_seed: int, max_rows: int) -> Iterator[dict]:
    from datasets import load_dataset

    ds = load_dataset(dataset, split="train").shuffle(seed=shuffle_seed)
    for i in range(min(max_rows, len(ds))):
        row = ds[i]
        yield {"filename": row["Filename"], "svg": row["Svg"]}
