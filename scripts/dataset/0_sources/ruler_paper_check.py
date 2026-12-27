"""Does the judge behave sensibly on the paper's own data? Scores (a) the dataset's reference SVG against its own rubric, (b) the same SVG against ANOTHER
prompt's rubric (mismatch), (c) a plain red circle against the own rubric. Expect reference far above both (a mismatched rubric still gives partial credit on its generic quality/style items). usage: ruler_paper_check.py [n=12]"""
import sys, os, json, time
from pathlib import Path
import numpy as np, pandas as pd
from svg_drawer.generative_svg.rl.ruler_judge import RulerJudge
from svg_drawer.common.seeds.render import render_png
ROOT = Path(__file__).resolve().parents[3]; n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
J = [json.loads(l) for l in open(ROOT / "data/ruler/paper_eval.jsonl")]
gt = {}
for f in ("RULER_Icon_19k.parquet", "RULER_Illustration_11k.parquet"):
    d = pd.read_parquet(ROOT / "data/ruler_paper" / f)
    for e, r in zip(d.extra_info, d.reward_model): gt[e["id"]] = r["ground_truth"]["gt_code"]
rows = [J[i] for i in list(range(0, 100, 100 // (n // 2)))[: n // 2]] + [J[100 + i] for i in list(range(0, 100, 100 // (n // 2)))[: n // 2]]   # icons + illustrations
circle = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 1000"><rect width="1000" height="1000" fill="#fff"/><circle cx="500" cy="500" r="300" fill="#e33"/></svg>'
png = {r["id"]: render_png(gt[r["id"]], 512) for r in rows}; ok = [r for r in rows if png[r["id"]]]
cases = [("reference vs own rubric", [png[r["id"]] for r in ok], ok), ("reference vs other rubric", [png[r["id"]] for r in ok], [ok[(i + 1) % len(ok)] for i in range(len(ok))]),
         ("red circle vs own rubric", [render_png(circle, 512)] * len(ok), ok)]
j = RulerJudge(os.environ.get("JUDGE_URL", "http://127.0.0.1:8098/v1/chat/completions"), workers=4); res = {}
for name, pngs, rub in cases:
    t = time.time(); out = j.score_many(pngs, [r["instruction"] for r in rub], [r["items"] for r in rub], detail=True); dt = time.time() - t
    R = [o[0] for o in out if o[0] is not None]; res[name] = R
    print(f"{name:28s} mean R {np.mean(R):.3f}  min {min(R):.2f} max {max(R):.2f}  parse failures {sum(o[0] is None for o in out)}  ({dt / len(out):.1f}s each)", flush=True)
    if name.startswith("reference vs own"): print("   per-item mean:", np.round(np.mean([o[1] for o in out if o[1]], 0), 2).tolist())
a, b, c = (np.mean(res[k]) for k in res); assert a > max(b, c) + 0.3, f"reference {a:.2f} not clearly above mismatch {b:.2f} / circle {c:.2f}"; print(f"CHECK OK: reference {a:.2f} >> mismatch {b:.2f}, circle {c:.2f}")
