"""P6 in GPU-safe stages (judge and 27B teacher cannot share the GPU).
  gen   : vLLM generation for base + adapter on TEST seeds   -> data/p6/<name>/outputs.parquet
  judge : render + judge score (teacher OFF)                  -> adds r0, judge_score
  teacher: teacher verify on every item (teacher ON)          -> adds teacher_score, gap; writes report.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from svg_drawer.common.config import load_config

if __name__ == '__main__':
    stage, name = sys.argv[1], sys.argv[2]
    cfg = load_config(); out = Path(cfg["data_dir"]) / "p6" / name; out.mkdir(parents=True, exist_ok=True)
    f = out / "outputs.parquet"

    if stage == "gen":
        from svg_drawer.common.eval.audit import generate_test_outputs
        adapter = sys.argv[3]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 1
        parts = [generate_test_outputs(cfg, "full", None, n).assign(model="base")]  # base = cfg policy.model (the SFT-merged model for SFT configs)
        if adapter != "none":
            parts.append(generate_test_outputs(cfg, "full", adapter, n).assign(model="policy"))
        pd.concat(parts).to_parquet(f)
    elif stage == "judge":
        from svg_drawer.judge.pointwise.infer import Judge
        from svg_drawer.generative_svg.rl.rewards import extract_svg
        from svg_drawer.common.seeds.render import Renderer
        jd = Path(sys.argv[3]); tau = float((jd / "tau.txt").read_text())
        df = pd.read_parquet(f); judge = Judge(cfg["judge"]["model"], adapter=str(jd))
        rend = Renderer(8); svgs = [extract_svg(c) for c in df.completion]
        pngs = rend.render_many([s or "" if s else "" for s in svgs]); rend.close()
        pngs = [p if s else None for p, s in zip(pngs, svgs)]
        js, r0, pdir = [], [], out / "renders"; pdir.mkdir(exist_ok=True)
        for i, (png, rub) in enumerate(zip(pngs, df.rubric)):
            r0.append(png is not None)
            if png is None: js.append(0.0); continue
            (pdir / f"{i}.png").write_bytes(png)
            js.append((1 + sum(p > tau for p in judge.p_yes([png] * len(rub), list(rub)))) / (1 + len(rub)))
        df.assign(r0=r0, judge_score=js).to_parquet(f)
    elif stage == "teacher":
        from svg_drawer.common.eval.report import make_report
        from svg_drawer.generative_svg.teacher.client import Teacher, load_prompt
        tc = cfg["teacher"]; t = Teacher(tc["base_url"], tc["model"], tc["parallel"]); vp = load_prompt("svg.verify")
        from svg_drawer.generative_svg.rl.rewards import item_weight
        ann = pd.read_parquet(Path(cfg["data_dir"]) / "p2" / "full" / "annotations.parquet").set_index("seed_id")
        df = pd.read_parquet(f); ts, tw, its = [], [], []
        for i, (ok, rub, sid) in enumerate(zip(df.r0, df.rubric, df.seed_id)):
            if not ok:
                ts.append(0.0); tw.append(0.0); its.append([]); continue
            v = t.verify_many((out / "renders" / f"{i}.png").read_bytes(), list(rub), vp)
            cat = {x["text"]: x["category"] for x in ann.loc[sid, "rubric"]}
            w = [item_weight(cat.get(r)) for r in rub]
            ts.append((1 + sum(v)) / (1 + len(rub))); tw.append((1 + sum(wi for wi, y in zip(w, v) if y)) / (1 + sum(w))); its.append([bool(y) for y in v])
        df = df.assign(teacher_score=ts, teacher_weighted=tw, teacher_items=its); df["gap"] = df.judge_score - df.teacher_score
        df.to_parquet(f)
        rep = "\n\n".join(make_report(g, f"{name}: {m}") for m, g in df.groupby("model"))
        (out / "report.md").write_text(rep); print(rep)
