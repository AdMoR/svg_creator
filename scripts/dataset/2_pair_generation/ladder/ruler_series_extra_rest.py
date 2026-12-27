"""[all remaining paper rows] Extra training drawings (big run) for the series dataset, from paper_train rows not already used (same filter as ruler_full_set.py). Writes data/ruler/series/extra10k.jsonl.
usage: ruler_series_extra.py [--n 8100]"""
import argparse, json, random, re
from pathlib import Path
import pandas as pd
from svg_drawer.generative_svg.rl.svg_harness import Doc
ROOT = Path(__file__).resolve().parents[4]
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=100000); a = ap.parse_args()
gt = {}
for f in ("RULER_Icon_19k.parquet", "RULER_Illustration_11k.parquet"):
    d = pd.read_parquet(ROOT / "data/ruler_paper" / f)
    for e, r in zip(d.extra_info, d.reward_model): gt[e["id"]] = r["ground_truth"]["gt_code"]
def usable(s):
    try:
        doc = Doc.parse(s); return set(re.findall(r"<([a-zA-Z]+)", s)) <= {"svg", "path"} and 1 <= len(doc.elems) <= 120 and len(s) <= 20000 and doc.render(64) is not None
    except Exception: return False
used = {json.loads(l)["id"] for f in ("full/drawings.jsonl", "paper_eval.jsonl", "series/extra.jsonl", "series/extra10k.jsonl") for l in open(ROOT / "data/ruler" / f)}
held = {json.loads(l)["id"] for l in open(ROOT / "data/ruler/rl08/prompts.jsonl")}; used |= held
T = [r for r in map(json.loads, open(ROOT / "data/ruler/paper_train.jsonl")) if r["id"] not in used]; rng = random.Random(2); rows = []
for src in ("icon", "illustration"):
    pool = [r for r in T if r["source"] == src]; rng.shuffle(pool); got = 0
    for r in pool:
        if got >= a.n // 2: break
        if usable(gt[r["id"]]): rows.append({**r, "split": "train", "svg": gt[r["id"]]}); got += 1
(ROOT / "data/ruler/series/extra_rest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print("extra drawings", len(rows))
