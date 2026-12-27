"""Merge P3 pairs with teacher-labelled run-1 policy samples (V6b), rebalance with a heavier on-policy share -> data/p3/v2."""
from pathlib import Path
import pandas as pd
from svg_drawer.common.config import load_config
from svg_drawer.judge.data.build import rebalance

cfg = load_config(); d = Path(cfg["data_dir"]) / "p3"
a = pd.read_parquet(d / "full" / "pairs.parquet")
b = pd.read_parquet(d / "full" / "pairs_v6.parquet").assign(variation_type="V6b")
df = pd.concat([a, b], ignore_index=True)
MIX = {"V0": .22, "V1": .08, "V2": .12, "V3": .12, "V4": .08, "V5": .08, "V6": .10, "V6b": .20}
out = d / "v2"; out.mkdir(exist_ok=True)
df.to_parquet(out / "pairs.parquet", index=False)
rb = rebalance(df, MIX); rb.to_parquet(out / "pairs_balanced.parquet", index=False)
print(len(rb), "label rate", rb.label.mean().round(3)); print(rb.groupby(["split", "variation_type"]).size().unstack(0))
