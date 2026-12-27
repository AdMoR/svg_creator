"""P3: build judge pairs (image, statement) -> label, V0..V6, from P2 annotations (+ P1b samples for V6).

Resumable: pairs.jsonl is append-only and keyed by (seed_id, variation_type, statement).
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import pandas as pd

from svg_drawer.common.seeds.render import Renderer
from svg_drawer.generative_svg.teacher.client import Teacher, load_prompt
from .hard_negatives import nearest_other_seeds
from .svg_mutate import KINDS, mutate
from .variations import additions, flip, generalize

# Target mix (plan P3 table). V0 is the remainder.
MIX = {"V0": 0.30, "V1": 0.10, "V2": 0.15, "V3": 0.15, "V4": 0.10, "V5": 0.10, "V6": 0.10}


def build_pairs(cfg: dict, p1_run: str, p2_run: str, p1b_run: str | None, out_run: str | None = None, limit: int | None = None) -> Path:
    import mlflow

    data = Path(cfg["data_dir"])
    seeds = pd.read_parquet(data / "p1" / p1_run / "seeds.parquet").set_index("seed_id")
    ann = pd.read_parquet(data / "p2" / p2_run / "annotations.parquet")
    if limit:
        ann = ann.head(limit)
    out_run = out_run or time.strftime("%Y%m%d-%H%M%S")
    out = data / "p3" / out_run
    (out / "images").mkdir(parents=True, exist_ok=True)
    pairs_path = out / "pairs.jsonl"
    seen = set()
    if pairs_path.exists():
        for l in pairs_path.read_text().splitlines():
            d = json.loads(l); seen.add((d["seed_id"], d["variation_type"], d["statement"]))

    tc = cfg["teacher"]
    teacher = Teacher(tc["base_url"], tc["model"], tc["parallel"])
    verify_p = load_prompt("svg.verify")
    renderer = Renderer(4, cfg["render"]["size"], cfg["render"]["background"], cfg["render"]["timeout_s"])
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(f"{cfg['mlflow']['experiment_prefix']}/p3_judge_data")
    mlflow.openai.autolog()
    neighbours = nearest_other_seeds(ann)
    by_id = ann.set_index("seed_id")
    p1b = pd.read_parquet(data / "p1b" / p1b_run / "samples.parquet") if p1b_run else None
    rng = random.Random(0)
    counts: dict[str, int] = {}
    discards = 0

    def emit(f, row: dict):
        key = (row["seed_id"], row["variation_type"], row["statement"])
        if key in seen:
            return
        seen.add(key)
        f.write(json.dumps(row) + "\n"); f.flush()
        counts[row["variation_type"]] = counts.get(row["variation_type"], 0) + 1

    with mlflow.start_run(run_name=f"p3-{out_run}"), pairs_path.open("a") as f:
        for r in ann.itertuples():
            img = data / "p1" / p1_run / "renders" / f"{r.seed_id}.png"
            png = img.read_bytes()
            items = [i["text"] for i in r.rubric]
            cats = {i["text"]: i["category"] for i in r.rubric}
            base = {"seed_id": r.seed_id, "split": r.split, "image_path": str(img), "image_kind": "seed"}
            with mlflow.start_span(name="p3_seed") as span:
                span.set_attributes({"seed_id": r.seed_id, "split": r.split, "batch": out_run})
                tid = span.trace_id
                # V0 positives
                for s in items:
                    emit(f, {**base, "statement": s, "label": True, "variation_type": "V0", "category": cats[s], "source_trace_id": r.trace_id})
                # V1 removal (+ short_prompt)
                emit(f, {**base, "statement": r.short_prompt, "label": True, "variation_type": "V1", "category": "object", "source_trace_id": r.trace_id})
                for s in rng.sample(items, min(2, len(items))):
                    g = generalize(teacher, png, s)
                    if g:
                        emit(f, {**base, "statement": g, "label": True, "variation_type": "V1", "category": cats[s], "source_trace_id": tid})
                # V2 additions
                kept, dropped = additions(teacher, png, r.description, items)
                discards += dropped
                for s in kept:
                    emit(f, {**base, "statement": s, "label": False, "variation_type": "V2", "category": "object", "source_trace_id": tid})
                # V3 flips
                for s in rng.sample(items, min(2, len(items))):
                    fl = flip(teacher, png, s)
                    if fl:
                        emit(f, {**base, "statement": fl, "label": False, "variation_type": "V3", "category": cats[s], "source_trace_id": tid})
                    else:
                        discards += 1
                # V4 mismatch (absence check mandatory)
                for other in neighbours.get(r.seed_id, [])[:2]:
                    s = rng.choice([i["text"] for i in by_id.loc[other].rubric])
                    if not teacher.verify(png, s, verify_p):
                        emit(f, {**base, "statement": s, "label": False, "variation_type": "V4", "category": "object", "source_trace_id": tid})
                    else:
                        discards += 1
                # V5 SVG mutations: re-verify every item on the mutated render; label = teacher answer
                kind = rng.choice(KINDS)
                msvg = mutate(seeds.loc[r.seed_id, "svg"], kind, rng)
                mpng = renderer.render(msvg) if msvg else None
                if mpng:
                    mp = out / "images" / f"{r.seed_id}_{kind}.png"; mp.write_bytes(mpng)
                    labels = teacher.verify_many(mpng, items, verify_p)
                    for s, lab in zip(items, labels):
                        emit(f, {**base, "image_path": str(mp), "image_kind": "mutation", "statement": s, "label": bool(lab),
                                 "variation_type": "V5", "category": cats[s], "source_trace_id": tid, "mutation": kind})
                # V6 on-policy samples
                if p1b is not None:
                    for s_row in p1b[(p1b.seed_id == r.seed_id) & p1b.render_path.notna()].head(1).itertuples():
                        pp = Path(s_row.render_path)
                        labels = teacher.verify_many(pp.read_bytes(), items, verify_p)
                        for s, lab in zip(items, labels):
                            emit(f, {**base, "image_path": str(pp), "image_kind": "policy", "statement": s, "label": bool(lab),
                                     "variation_type": "V6", "category": cats[s], "source_trace_id": tid})
        mlflow.log_metrics({f"n_{k}": v for k, v in counts.items()})
        mlflow.log_metric("discarded_candidates", discards)
    renderer.close()
    df = pd.DataFrame([json.loads(l) for l in pairs_path.read_text().splitlines()])
    df["pair_id"] = [f"{out_run}-{i:06d}" for i in range(len(df))]
    df.to_parquet(out / "pairs.parquet", index=False)
    rb = rebalance(df)  # target mix of plan P3; training/eval read this file
    rb.to_parquet(out / "pairs_balanced.parquet", index=False)
    print("balanced label rate:", rb.label.mean(), rb.groupby("variation_type").size().to_dict())
    print(df.groupby(["variation_type", "label"]).size())
    return out


def rebalance(df: pd.DataFrame, mix: dict[str, float] | None = None, seed: int = 0) -> pd.DataFrame:
    """Subsample each split so variation types follow the target mix (types with no rows, e.g. V6 without P1b, are
    dropped and the mix renormalised). The largest N such that every type quota is met is used."""
    mix = dict(mix or MIX)
    parts = []
    for _, g in df.groupby("split"):
        have = {t: len(g[g.variation_type == t]) for t in mix if (g.variation_type == t).any()}
        tot = sum(mix[t] for t in have)
        n = min(have[t] / (mix[t] / tot) for t in have)
        for t in have:
            sub = g[g.variation_type == t]
            parts.append(sub.sample(int(n * mix[t] / tot), random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
