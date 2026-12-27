"""P0 task 8: Qwen3.5-0.8B loads with image input and p(yes) is readable from logits."""
from pathlib import Path
import pandas as pd
from svg_drawer.common.config import load_config
from svg_drawer.judge.pointwise.infer import Judge

cfg = load_config()
j = Judge(cfg["judge"]["model"])
print("yes ids", j.yes, "no ids", j.no)
s = pd.read_parquet(Path(cfg["data_dir"]) / "p1" / "v1" / "seeds.parquet").head(2)
pngs = [(Path(cfg["data_dir"]) / "p1" / "v1" / "renders" / f"{i}.png").read_bytes() for i in s.seed_id]
print(j.p_yes(pngs, ["The image contains a drawing.", "The image is a photograph of a cat."]))
