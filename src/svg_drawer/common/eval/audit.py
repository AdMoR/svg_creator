"""P6: score policy outputs on TEST seeds with the judge AND the teacher; gap = judge - teacher."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from svg_drawer.generative_svg.rl.rewards import extract_svg
from svg_drawer.common.seeds.render import Renderer
from svg_drawer.generative_svg.teacher.client import Teacher, load_prompt


def generate_test_outputs(cfg: dict, p2_run: str, adapter: str | None, n: int = 1, temperature: float = 0.7) -> pd.DataFrame:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    ann = pd.read_parquet(Path(cfg["data_dir"]) / "p2" / p2_run / "annotations.parquet")
    ann = ann[ann.split == "test"].reset_index(drop=True)
    llm = LLM(cfg["policy"]["model"], gpu_memory_utilization=0.5, max_model_len=4096, enable_lora=bool(adapter), max_lora_rank=32)
    sp = SamplingParams(n=n, temperature=temperature, max_tokens=cfg["policy"]["max_completion"])
    sys_p = load_prompt("svg.policy")
    msgs = [[{"role": "system", "content": sys_p}, {"role": "user", "content": d}] for d in ann.description]
    outs = llm.chat(msgs, sp, lora_request=LoRARequest("policy", 1, adapter) if adapter else None, chat_template_kwargs={"enable_thinking": False})
    rows = [{"seed_id": r.seed_id, "k": k, "completion": c.text, "rubric": [i["text"] for i in r.rubric], "tags": r.tags, "difficulty_bucket": r.difficulty_bucket}
            for r, o in zip(ann.itertuples(), outs) for k, c in enumerate(o.outputs)]
    return pd.DataFrame(rows)


def audit(cfg: dict, outputs: pd.DataFrame, judge, tau: float) -> pd.DataFrame:
    """Add r0, judge_score, teacher_score, gap. `judge` is a loaded Judge; teacher must be running."""
    tc = cfg["teacher"]
    teacher = Teacher(tc["base_url"], tc["model"], tc["parallel"])
    vp = load_prompt("svg.verify")
    renderer = Renderer(8, cfg["render"]["size"], cfg["render"]["background"], cfg["render"]["timeout_s"])
    svgs = [extract_svg(c) for c in outputs.completion]
    pngs = renderer.render_many([s or "" for s in svgs])
    renderer.close()
    js, ts, r0 = [], [], []
    for png, rub in zip(pngs, outputs.rubric):
        ok = png is not None
        r0.append(ok)
        if not ok:
            js.append(0.0); ts.append(0.0); continue
        pj = judge.p_yes([png] * len(rub), list(rub))
        tv = teacher.verify_many(png, list(rub), vp)
        js.append((1 + sum(p > tau for p in pj)) / (1 + len(rub)))
        ts.append((1 + sum(tv)) / (1 + len(rub)))
    df = outputs.assign(r0=r0, judge_score=js, teacher_score=ts)
    df["gap"] = df.judge_score - df.teacher_score
    return df
