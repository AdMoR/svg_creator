"""Judge pair dataset helpers."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_pairs(p3_run_dir: str | Path, split: str) -> pd.DataFrame:
    f = Path(p3_run_dir) / "pairs_balanced.parquet"
    df = pd.read_parquet(f if f.exists() else Path(p3_run_dir) / "pairs.parquet")
    return df[df.split == split].reset_index(drop=True)


def balance(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Downsample the majority label to ~50/50."""
    pos, neg = df[df.label], df[~df.label]
    n = min(len(pos), len(neg))
    return pd.concat([pos.sample(n, random_state=seed), neg.sample(n, random_state=seed)]).sample(frac=1, random_state=seed).reset_index(drop=True)
