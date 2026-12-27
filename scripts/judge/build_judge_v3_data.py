"""Judge data v3 = v2 sources + V7 (random shapes) + V8 (other seed's base output) negatives, rebalanced -> data/p3/v3."""
from pathlib import Path
import pandas as pd
from svg_drawer.common.config import load_config
from svg_drawer.judge.data.build import rebalance

cfg = load_config(); d = Path(cfg["data_dir"]) / "p3"
a = pd.read_parquet(d / "full" / "pairs.parquet")
b = pd.read_parquet(d / "full" / "pairs_v6.parquet").assign(variation_type="V6b")
n = pd.read_parquet(d / "neg_full" / "pairs_neg.parquet")
df = pd.concat([a, b, n], ignore_index=True)
MIX = {"V0": .18, "V1": .07, "V2": .10, "V3": .10, "V4": .07, "V5": .07, "V6": .08, "V6b": .15, "V7": .09, "V8": .09}
out = d / "v3"; out.mkdir(exist_ok=True)
df.to_parquet(out / "pairs.parquet", index=False)
rb = rebalance(df, MIX); rb.to_parquet(out / "pairs_balanced.parquet", index=False)
print(len(rb), "label rate", rb.label.mean().round(3)); print(rb.groupby(["split", "variation_type"]).size().unstack(0))
