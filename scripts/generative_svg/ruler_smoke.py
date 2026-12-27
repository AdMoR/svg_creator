"""Judge smoke test (no training): scores a few hand-written SVGs against eval rubrics and checks the server, parsing and timing.
usage: ruler_smoke.py   (judge server must be up)"""
import json, time, os
from pathlib import Path
from svg_drawer.generative_svg.rl.ruler_judge import RulerJudge
from svg_drawer.common.seeds.render import render_png
ROOT = Path(__file__).resolve().parents[2]
R = [json.loads(l) for l in open(ROOT / "data/ruler/paper_eval.jsonl")][:4]
SVG = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><rect width="100" height="100" fill="#fff"/><circle cx="50" cy="50" r="30" fill="#e33"/></svg>',
       '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><rect width="100" height="100" fill="#fff"/></svg>']
j = RulerJudge(os.environ.get("JUDGE_URL", "http://127.0.0.1:8098/v1/chat/completions"), workers=8)
pngs = [render_png(s, 512) for s in SVG for _ in R]; q = [r["instruction"] for _ in SVG for r in R]; it = [r["items"] for _ in SVG for r in R]
t = time.time(); res = j.score_many(pngs, q, it, detail=True); dt = time.time() - t
for k, (r, s, raw) in enumerate(res): print(("circle" if k < len(R) else "blank"), "R=", None if r is None else round(r, 3), s)
fails = sum(r[0] is None for r in res); print(f"{len(res)} judgments in {dt:.1f}s ({dt / len(res):.1f}s each, parallel), parse failures: {fails}")
assert fails == 0, "judge returned unparsable output"; print("SMOKE OK")
