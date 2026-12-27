"""Extra judge negatives (all label False):

V7  random SVG shapes: every rubric item of a seed must be false for a render of random shapes.
V8  base-model (Qwen3.5-0.8B) output written for a *different* seed: none of the current seed's Identity or Structure
    items may match it.

Both are checked by a verifier model; any (image, item) it still judges true is discarded, so the negatives are clean.
"""
from __future__ import annotations

import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from svg_drawer.generative_svg.rl.rewards import CATEGORY_GROUP
from svg_drawer.common.seeds.render import Renderer
from svg_drawer.generative_svg.teacher.client import load_prompt

CHECKED_GROUPS = {"identity", "structure"}  # V8: appearance/background items can coincide by chance (both black, both white)


def _hex(rng: random.Random) -> str:
    return "#%02x%02x%02x" % (rng.randrange(256), rng.randrange(256), rng.randrange(256))


def random_svg(rng: random.Random) -> str:
    """1-6 random shapes on a 100x100 canvas, random colours, mostly a non-white background."""
    parts = []
    if rng.random() < 0.7:
        parts.append(f'<rect width="100" height="100" fill="{_hex(rng)}"/>')
    for _ in range(rng.randint(1, 6)):
        k = rng.choice(["circle", "rect", "ellipse", "polygon", "path", "line"])
        paint = f'fill="{_hex(rng)}"' if rng.random() < 0.75 else f'fill="none" stroke="{_hex(rng)}" stroke-width="{rng.randint(1, 8)}"'
        if k == "circle":
            parts.append(f'<circle cx="{rng.randint(10, 90)}" cy="{rng.randint(10, 90)}" r="{rng.randint(4, 35)}" {paint}/>')
        elif k == "rect":
            parts.append(f'<rect x="{rng.randint(0, 70)}" y="{rng.randint(0, 70)}" width="{rng.randint(8, 60)}" height="{rng.randint(8, 60)}" rx="{rng.randint(0, 12)}" {paint}/>')
        elif k == "ellipse":
            parts.append(f'<ellipse cx="{rng.randint(15, 85)}" cy="{rng.randint(15, 85)}" rx="{rng.randint(5, 40)}" ry="{rng.randint(5, 30)}" {paint}/>')
        elif k == "polygon":
            cx, cy, n = rng.randint(25, 75), rng.randint(25, 75), rng.randint(3, 7)
            ang = sorted(rng.uniform(0, 2 * math.pi) for _ in range(n))
            pts = " ".join(f"{cx + rng.randint(8, 30) * math.cos(a):.0f},{cy + rng.randint(8, 30) * math.sin(a):.0f}" for a in ang)
            parts.append(f'<polygon points="{pts}" {paint}/>')
        elif k == "path":
            p = [(rng.randint(0, 100), rng.randint(0, 100)) for _ in range(5)]
            parts.append(f'<path d="M{p[0][0]},{p[0][1]} Q{p[1][0]},{p[1][1]} {p[2][0]},{p[2][1]} T{p[3][0]},{p[3][1]} L{p[4][0]},{p[4][1]} Z" {paint}/>')
        else:
            parts.append(f'<line x1="{rng.randint(0, 100)}" y1="{rng.randint(0, 100)}" x2="{rng.randint(0, 100)}" y2="{rng.randint(0, 100)}" stroke="{_hex(rng)}" stroke-width="{rng.randint(1, 10)}"/>')
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">' + "".join(parts) + "</svg>"


def build_negatives(cfg: dict, p2_run: str, p1b_run: str, out_run: str, backend: str = "anthropic", per_seed_v8: int = 2,
                    limit: int | None = None, seed: int = 0) -> Path:
    import mlflow

    data = Path(cfg["data_dir"])
    ann = pd.read_parquet(data / "p2" / p2_run / "annotations.parquet")
    if limit:
        ann = ann.head(limit)
    out = data / "p3" / out_run
    (out / "images").mkdir(parents=True, exist_ok=True)
    samples = pd.read_parquet(data / "p1b" / p1b_run / "samples.parquet")
    samples = samples[samples.render_path.notna() & samples.r0]
    by_seed = {k: g.render_path.tolist() for k, g in samples.groupby("seed_id")}
    pool = [s for s in by_seed if s in set(ann.seed_id)] or list(by_seed)
    if backend == "anthropic":
        from svg_drawer.generative_svg.teacher.anthropic_client import AnthropicTeacher

        teacher = AnthropicTeacher()
    else:
        from svg_drawer.generative_svg.teacher.client import Teacher

        tc = cfg["teacher"]
        teacher = Teacher(tc["base_url"], tc["model"], tc["parallel"])
    verify_p = load_prompt("svg.verify")
    renderer = Renderer(4, cfg["render"]["size"], cfg["render"]["background"], cfg["render"]["timeout_s"])
    rng = random.Random(seed)
    tasks = []  # (meta, image_path, png, [(statement, category)])
    for r in ann.itertuples():
        items = [(i["text"], i["category"]) for i in r.rubric]
        meta = {"seed_id": r.seed_id, "split": r.split}
        svg = random_svg(rng)
        png = renderer.render(svg)
        if png:
            p = out / "images" / f"{r.seed_id}_random.png"; p.write_bytes(png)
            tasks.append(({**meta, "variation_type": "V7", "image_kind": "random_shapes"}, str(p), png, items))
        chk = [(t, c) for t, c in items if CATEGORY_GROUP.get(c, "appearance") in CHECKED_GROUPS]
        others = [s for s in pool if s != r.seed_id]
        for b in rng.sample(others, min(per_seed_v8, len(others))):
            path = rng.choice(by_seed[b])
            tasks.append(({**meta, "variation_type": "V8", "image_kind": "foreign_base_sample", "image_seed_id": b}, path, Path(path).read_bytes(), chk))
    renderer.close()

    def run(t):
        meta, path, png, items = t
        return t, teacher.verify_many(png, [s for s, _ in items], verify_p) if items else []

    rows, discarded = [], {"V7": 0, "V8": 0}
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(f"{cfg['mlflow']['experiment_prefix']}/p3_judge_data")
    with mlflow.start_run(run_name=f"p3-negatives-{out_run}"), ThreadPoolExecutor(6) as ex:
        mlflow.log_params({"p2_run": p2_run, "p1b_run": p1b_run, "verifier": backend, "per_seed_v8": per_seed_v8})
        for k, (t, verdicts) in enumerate(ex.map(run, tasks), 1):
            meta, path, _, items = t
            for (stmt, cat), says_true in zip(items, verdicts):
                if says_true:
                    discarded[meta["variation_type"]] += 1
                    continue
                rows.append({**meta, "image_path": path, "statement": stmt, "label": False, "category": cat, "source_trace_id": None, "mutation": None})
            if k % 200 == 0:
                print(f"{k}/{len(tasks)} pairs={len(rows)} discarded={discarded}", flush=True)
        df = pd.DataFrame(rows)
        df["pair_id"] = [f"{out_run}-{i:06d}" for i in range(len(df))]
        df.to_parquet(out / "pairs_neg.parquet", index=False)
        mlflow.log_metrics({f"n_{k}": int((df.variation_type == k).sum()) for k in ("V7", "V8")} | {f"discarded_{k}": v for k, v in discarded.items()})
    print(df.groupby("variation_type").size().to_dict(), "discarded (verifier said true):", discarded)
    return out
