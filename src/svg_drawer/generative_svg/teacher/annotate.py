"""P2: annotate each seed (image only), verify every rubric item, drop failures, write annotations.parquet.

Idempotent/resumable: seeds already present in the output parquet shard directory are skipped.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from .client import Teacher, load_prompt
from .schemas import annotation_json_schema

MIN_ITEMS_AFTER_VERIFY = 4


def annotate_seed(teacher: Teacher, png: bytes, annotate_prompt: str, verify_prompt: str, schema: dict, temperature: float) -> dict | None:
    ann = teacher.annotate(png, annotate_prompt, schema, temperature)
    items = ann["rubric"]
    verdicts = teacher.verify_many(png, [i["text"] for i in items], verify_prompt)
    kept = [i for i, v in zip(items, verdicts) if v]
    dropped = [i for i, v in zip(items, verdicts) if not v]
    if len(kept) < MIN_ITEMS_AFTER_VERIFY:
        return None
    return {**ann, "rubric": kept, "dropped_items": dropped}


def run_annotation(cfg: dict, p1_run: str, limit: int | None, thinking: bool = False, run_id: str | None = None, backend: str = "local", model: str | None = None) -> Path:
    import mlflow

    tc = cfg["teacher"]
    p1 = Path(cfg["data_dir"]) / "p1" / p1_run
    seeds = pd.read_parquet(p1 / "seeds.parquet")
    if limit:
        seeds = seeds.sample(min(limit, len(seeds)), random_state=0)
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
    out = Path(cfg["data_dir"]) / "p2" / run_id
    out.mkdir(parents=True, exist_ok=True)
    shard = out / "annotations.jsonl"
    done = set()
    if shard.exists():
        done = {json.loads(l)["seed_id"] for l in shard.read_text().splitlines() if l.strip()}

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(f"{cfg['mlflow']['experiment_prefix']}/p2_annotation")
    if backend == "anthropic":
        from .anthropic_client import AnthropicTeacher

        mlflow.anthropic.autolog()
        teacher = AnthropicTeacher(model or "claude-haiku-5-5", parallel=8)
    else:
        mlflow.openai.autolog()
        teacher = Teacher(tc["base_url"], tc["model"], tc["parallel"], thinking)
    ap, vp, schema = load_prompt("svg.annotate"), load_prompt("svg.verify"), annotation_json_schema()
    n_ok = n_fail = 0
    with mlflow.start_run(run_name=f"annotate-{run_id}-{backend}-think{int(thinking)}"):
        mlflow.log_params({"p1_run": p1_run, "thinking": thinking, "limit": limit, "backend": backend, "model": model or tc["model"]})
        todo = [r for r in seeds.itertuples() if r.seed_id not in done]

        def work(r):
            png = (p1 / "renders" / f"{r.seed_id}.png").read_bytes()
            try:
                return r, annotate_seed(teacher, png, ap, vp, schema, tc["annotate_temperature"]), None
            except Exception as e:
                return r, None, repr(e)

        from concurrent.futures import ThreadPoolExecutor, as_completed

        workers = 6 if backend == "anthropic" else 1  # local llama-server has 2 slots already used by verify_many
        with ThreadPoolExecutor(workers) as ex:
            for k, fut in enumerate(as_completed([ex.submit(work, r) for r in todo]), 1):
                r, res, err = fut.result()
                if err:
                    print("error", r.seed_id, err, flush=True)
                if res is None:
                    n_fail += 1
                else:
                    n_ok += 1
                    row = {"seed_id": r.seed_id, "split": r.split, **res, "trace_id": None, "prompt_versions": {"annotate": "local", "verify": "local"}}
                    with shard.open("a") as f:
                        f.write(json.dumps(row) + "\n")
                if k % 50 == 0:
                    print(f"{k}/{len(todo)} ok={n_ok} fail={n_fail}", flush=True)
        mlflow.log_metrics({"n_ok": n_ok, "n_failed_or_dropped": n_fail})
    _finalize(out, shard, seeds)
    return out


def _finalize(out: Path, shard: Path, seeds: pd.DataFrame) -> None:
    import numpy as np

    from svg_drawer.common.seeds.features import complexity_score

    df = pd.DataFrame([json.loads(l) for l in shard.read_text().splitlines() if l.strip()])
    if df.empty:
        return
    df = df.merge(seeds[["seed_id", "n_elements", "n_path_cmds", "n_colors", "svg_tokens"]], on="seed_id")
    z = complexity_score(df)
    ordinal = df.tags.map(lambda t: {"low": 0, "medium": 1, "high": 2}[t["visual_complexity"]]).to_numpy(float)
    mix = z + (ordinal - ordinal.mean()) / (ordinal.std() or 1)
    df["difficulty_bucket"] = pd.qcut(pd.Series(mix).rank(method="first"), 3, labels=["easy", "medium", "hard"]).astype(str)
    df.drop(columns=["n_elements", "n_path_cmds", "n_colors", "svg_tokens"]).to_parquet(out / "annotations.parquet", index=False)
