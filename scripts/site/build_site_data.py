"""Build lib/exploration.json (numbers + example renders) for the /exploration site page from local data/.
Examples are random test prompts (fixed seed), not hand-picked. Run: python scripts/site/build_site_data.py"""
import base64, io, json
from pathlib import Path

import pandas as pd
from PIL import Image

from svg_drawer.common.config import load_config
from svg_drawer.generative_svg.rl.rewards import extract_svg
from svg_drawer.common.seeds.render import Renderer

cfg = load_config()
rend = None


def thumb(svg):
    """SVG text -> small PNG data URI, None if it does not render."""
    png = rend.render_many([svg])[0] if svg else None
    if not png:
        return None
    b = io.BytesIO()
    Image.open(io.BytesIO(png)).convert("RGB").resize((220, 220), Image.LANCZOS).save(b, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def rubric_run(root, models, n=4):
    d = pd.read_parquet(root / "dataset.parquet").set_index("seed_id")
    seeds = pd.read_parquet(root / "seeds.parquet").set_index("seed_id")
    ev = {m: pd.read_parquet(root / "eval" / m / "scored.parquet") for m, _ in models}
    bars = []
    for m, label in [("reference", "Reference SVGs")] + models:
        r = ev[m] if m in ev else pd.read_parquet(root / "eval" / m / "scored.parquet")
        t = r[r.split == "test"]
        bars.append({"label": label, "score": t.score.mean(), "valid": t.r0.mean(), "n": len(t)})
    examples = []
    for sid in d[d.split == "test"].sample(n, random_state=0).index:
        cells = [{"label": "Reference", "img": thumb(seeds.loc[sid, "svg"]), "score": None}]
        for m, label in models:
            x = ev[m][(ev[m].seed_id == sid) & (ev[m].k == 0)].iloc[0]
            cells.append({"label": label, "img": thumb(extract_svg(x.completion)), "score": x.score})
        examples.append({"text": d.loc[sid, "instruction"], "cells": cells})
    return {"bars": bars, "examples": examples}


def main():
    global rend
    rend = Renderer(8, cfg["render"]["size"], cfg["render"]["background"], cfg["render"]["timeout_s"])


    out = {}
    # 1. GRPO on simple icons
    runs = {n: pd.read_parquet(f"data/p6/{n}/outputs.parquet") for n in ["run1", "run2", "run3", "run4", "sft"]}
    bars = []
    for n, label in [("sft", "SFT only"), ("run1", "Run 1"), ("run2", "Run 2"), ("run3", "Run 3"), ("run4", "Run 4")]:
        r = runs[n]
        pol = r if n == "sft" else r[r.model != "base"]  # the SFT-only file labels its single model "base"
        bars.append({"label": label, "score": pol.teacher_score.fillna(0).mean(), "valid": pol.r0.mean()})
    r = runs["run4"]
    base, pol = r[r.model == "base"].set_index("seed_id"), r[r.model != "base"].set_index("seed_id")
    ex = []
    ann = pd.read_parquet("data/p2/full/annotations.parquet").set_index("seed_id")
    seeds = pd.read_parquet("data/p1/v2/seeds.parquet").set_index("seed_id")
    for sid in pol.sample(6, random_state=0).index:
        cells = [{"label": label, "img": thumb(extract_svg(t.loc[sid, "completion"])), "score": float(t.loc[sid, "teacher_score"])}
                 for label, t in [("Base", base), ("Run 4", pol)]]
        cells.insert(0, {"label": "Reference", "img": thumb(seeds.loc[sid, "svg"]), "score": None})
        ex.append({"text": ann.loc[sid, "short_prompt"], "full": ann.loc[sid, "description"], "cells": cells})
    out["icons"] = {"bars": bars, "base": float(base.teacher_score.fillna(0).mean()), "examples": ex, "models": sorted(r.model.unique())}

    # 2. Verifier probes
    p = pd.read_parquet("data/analysis/probes/probes.parquet")
    for v in ["teacher", "haiku", "judge"]:
        p[v + "_ok"] = p[v] == p.label
    cats = p.groupby("category")[["haiku_ok", "teacher_ok", "judge_ok"]].mean().sort_values("judge_ok")
    miss = p[(p.category == "count") & ~p.judge_ok].sample(3, random_state=0)
    out["probes"] = {
        "n": len(p),
        "overall": {v: p[v + "_ok"].mean() for v in ["haiku", "teacher", "judge"]},
        "categories": [{"label": c, **{v: row[v + "_ok"] for v in ["haiku", "teacher", "judge"]}} for c, row in cats.iterrows()],
        "misses": [{"statement": m.statement, "truth": bool(m.label), "judge": bool(m.judge),
                    "img": "data:image/png;base64," + base64.b64encode(Path(m.image_path).read_bytes()).decode()} for m in miss.itertuples()],
    }

    # 3. Hierarchical rubrics
    v0, v1 = Path("data/hr_v0_sentence10k"), Path("data/hr")
    out["v0"] = rubric_run(v0, [("base", "Base"), ("sft_204", "SFT 204"), ("grpo_from_sft204", "SFT + GRPO"), ("grpo_from_base", "GRPO")])
    out["v1"] = rubric_run(v1, [("base_T0.7", "Base"), ("sft_1000_T0.7", "SFT 1k"), ("sft_5000_T0.7", "SFT 5k")])
    d = pd.read_parquet(v0 / "dataset.parquet")
    row = d[d.split == "test"].sample(4, random_state=0).iloc[0]
    out["tree"] = {"instruction": row.instruction, "items": [{"text": s, "level": int(l), "parent": int(q)} for s, l, q in zip(row.statements, row.levels, row.parents)],
                   "img": thumb(pd.read_parquet(v0 / "seeds.parquet").set_index("seed_id").loc[row.seed_id, "svg"])}

    # 4. Sampling grids
    out["grid"] = []
    for m, label in [("base", "Base model"), ("sft_10000", "SFT 10k")]:
        g = pd.read_parquet(v1 / "grid" / f"{m}_A_temp_rep.parquet")
        out["grid"].append({"label": label, "cells": [{"t": x.temperature, "rp": x.repetition_penalty, "score": x.score, "valid": x.valid, "truncated": x.truncated} for x in g.itertuples()]})

    rend.close()
    Path("lib/exploration.json").write_text(json.dumps(out, default=float))
    for k in ["icons", "v0", "v1"]:
        print(k, pd.DataFrame(out[k]["bars"]).round(3).to_string(index=False))
    print(out["icons"]["base"], out["icons"]["models"], out["probes"]["overall"], Path("lib/exploration.json").stat().st_size)


if __name__ == "__main__":  # the renderer uses spawn workers that re-import this file
    main()
