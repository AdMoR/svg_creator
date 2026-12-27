"""Describe the SFT seeds (disjoint from the GRPO seeds) with Claude Haiku: description-only prompts, no rubric."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from svg_drawer.generative_svg.teacher.anthropic_client import AnthropicTeacher

PROMPT = ("You are describing an image so that an artist could redraw it from the text alone. Look only at the image. "
          "Write a detailed, purely visual description of 60-150 words: main subject, key parts, colors, layout and relative positions, background. "
          "Never mention SVG, icon file, vector or coordinates.")
SCHEMA = {"type": "object", "properties": {"description": {"type": "string"}}, "required": ["description"]}


def describe_seeds(cfg: dict, p1_run: str = "sft", out_name: str = "descriptions", workers: int = 12) -> Path:
    p1 = Path(cfg["data_dir"]) / "p1" / p1_run
    seeds = pd.read_parquet(p1 / "seeds.parquet")
    out = Path(cfg["data_dir"]) / "sft"; out.mkdir(exist_ok=True)
    f = out / f"{out_name}.parquet"
    done = pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["seed_id", "description"])
    todo = [r for r in seeds.itertuples() if r.seed_id not in set(done.seed_id)]
    t = AnthropicTeacher(parallel=1)

    def work(r):
        try:
            return r.seed_id, t.annotate((p1 / "renders" / f"{r.seed_id}.png").read_bytes(), PROMPT, SCHEMA)["description"]
        except Exception as e:
            print("error", r.seed_id, repr(e)[:120], flush=True); return r.seed_id, None

    rows = done.to_dict("records")
    with ThreadPoolExecutor(workers) as ex:
        for k, (sid, d) in enumerate(ex.map(work, todo), 1):
            if d:
                rows.append({"seed_id": sid, "description": d})
            if k % 200 == 0:
                print(f"{k}/{len(todo)}", flush=True); pd.DataFrame(rows).to_parquet(f)
    pd.DataFrame(rows).to_parquet(f)
    print("described", len(rows))
    return f
