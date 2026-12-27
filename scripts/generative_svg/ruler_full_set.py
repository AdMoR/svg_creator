"""Manifest for the full-scale run: --n-train drawings from the paper's training rows (half icons, half illustrations) and the eval drawings never used in the
pilot (test). Only flat path-only SVGs the harness can parse and render are kept. Writes data/ruler/full/drawings.jsonl (with the reference SVG)."""
import argparse, json, random, re
from pathlib import Path
import pandas as pd
from svg_drawer.generative_svg.rl.svg_harness import Doc
ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument("--n-train", type=int, default=1000); a = ap.parse_args()
gt = {}
for f in ("RULER_Icon_19k.parquet", "RULER_Illustration_11k.parquet"):
    d = pd.read_parquet(ROOT / "data/ruler_paper" / f)
    for e, r in zip(d.extra_info, d.reward_model): gt[e["id"]] = r["ground_truth"]["gt_code"]
def usable(r):
    s = gt[r["id"]]
    try:
        doc = Doc.parse(s); return set(re.findall(r"<([a-zA-Z]+)", s)) <= {"svg", "path"} and len(doc.elems) >= 1 and len(doc.elems) <= 120 and len(s) <= 20000 and doc.render(64) is not None
    except Exception: return False
T = [json.loads(l) for l in open(ROOT / "data/ruler/paper_train.jsonl")]; E = [json.loads(l) for l in open(ROOT / "data/ruler/paper_eval.jsonl")]
rng = random.Random(0); rows = []
for src in ("icon", "illustration"):
    pool = [r for r in T if r["source"] == src]; rng.shuffle(pool); got = 0
    for r in pool:
        if got >= a.n_train // 2: break
        if usable(r): rows.append({**r, "split": "train", "svg": gt[r["id"]]}); got += 1
rows += [{**r, "split": "test", "svg": gt[r["id"]]} for r in E[50:100] + E[150:200] if usable(r)]
out = ROOT / "data/ruler/full"; out.mkdir(parents=True, exist_ok=True)
with open(out / "drawings.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print({s: sum(r["split"] == s for r in rows) for s in ("train", "test")})
