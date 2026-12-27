"""Evaluate a policy on the rubric dataset (data/hr/dataset.parquet).
  gen   <name> <model_path|base> [adapter|none] [n=1] [T=0.1] [repetition_penalty=1.05]  vLLM generation on all 1000 prompts -> data/hr/eval/<name>/outputs.parquet   (judge OFF)
  judge <name> [judge_dir=data/checkpoints/judge_v4]            render + hierarchical judge scoring (adds r0, score, L1..L3, sizes)
  ref   judge scoring of the reference SVGs (sanity ceiling)    -> data/hr/eval/reference
  report <name> ...                                             markdown table over train/test halves
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from svg_drawer.common.config import load_config
from svg_drawer.generative_svg.teacher.client import load_prompt

cfg = load_config(); D = Path(cfg["data_dir"]) / "hr"


def ds() -> pd.DataFrame:
    return pd.read_parquet(D / "dataset.parquet")


def gen(name, model, adapter="none", n=1, temp=0.1, rep=1.05):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    d = ds(); out = D / "eval" / name; out.mkdir(parents=True, exist_ok=True)
    mp = cfg["policy"]["model"] if model == "base" else model
    ad = None if adapter == "none" else adapter
    llm = LLM(mp, gpu_memory_utilization=0.5, max_model_len=cfg["policy"]["max_completion"] + 1024, enable_lora=bool(ad), max_lora_rank=32, seed=0)
    sp = SamplingParams(n=int(n), temperature=float(temp), repetition_penalty=float(rep), max_tokens=cfg["policy"]["max_completion"], seed=0)
    sys_p = load_prompt("svg.policy")
    msgs = [[{"role": "system", "content": sys_p}, {"role": "user", "content": t}] for t in d.instruction]
    outs = llm.chat(msgs, sp, lora_request=LoRARequest("policy", 1, ad) if ad else None, chat_template_kwargs={"enable_thinking": False})
    rows = [{"seed_id": r.seed_id, "split": r.split, "k": k, "completion": c.text, "n_tokens": len(c.token_ids), "truncated": c.finish_reason == "length"}
            for r, o in zip(d.itertuples(), outs) for k, c in enumerate(o.outputs)]
    pd.DataFrame(rows).to_parquet(out / "outputs.parquet"); print("generated", len(rows))


def judge_stage(name, judge_dir="data/checkpoints/judge_v4"):
    from svg_drawer.judge.hrubric.score import hier_score, judge_hier
    from svg_drawer.judge.pointwise.infer import Judge
    from svg_drawer.generative_svg.rl.rewards import extract_svg
    from svg_drawer.common.seeds.render import Renderer

    d = ds().set_index("seed_id"); out = D / "eval" / name; f = out / "outputs.parquet"
    df = pd.read_parquet(f) if name != "reference" else None
    if name == "reference":
        out.mkdir(parents=True, exist_ok=True)
        seeds = pd.read_parquet(D / "seeds.parquet").set_index("seed_id")
        df = pd.DataFrame({"seed_id": d.index, "split": d.split.values, "k": 0, "completion": [seeds.loc[s, "svg"] for s in d.index], "n_tokens": 0, "truncated": False})
    jd = Path(judge_dir); tau = float((jd / "tau.txt").read_text())
    judge = Judge(cfg["judge"]["model"], adapter=str(jd), batch_size=32)
    rend = Renderer(8, cfg["render"]["size"], cfg["render"]["background"], cfg["render"]["timeout_s"])
    svgs = [extract_svg(c) for c in df.completion]
    pngs = rend.render_many([s or "" for s in svgs]); rend.close()
    pngs = [p if s else None for p, s in zip(pngs, svgs)]
    rec = []
    for i, (sid, png, svg) in enumerate(zip(df.seed_id, pngs, svgs)):
        r = d.loc[sid]; st, par, lv = list(r.statements), list(r.parents), list(r.levels)
        base = {"r0": png is not None, "svg_chars": len(svg) if svg else 0, "has_text": bool(svg and "<text" in svg), "n_path": svg.count("<path") if svg else 0}
        if png is None:
            rec.append({**base, "score": 0.0, "raw": 0.0, "L1": 0.0, "L2": 0.0, "L3": 0.0, "passed": [False] * len(st)}); continue
        (out / "renders").mkdir(exist_ok=True); (out / "renders" / f"{i}.png").write_bytes(png)
        passed, _ = judge_hier(judge.p_yes, png, st, par, tau)
        sc, info = hier_score(par, passed, lv)
        rec.append({**base, "score": sc, **info, "passed": passed})
        if i % 200 == 0: print(i, len(df), flush=True)
    res = pd.concat([df.reset_index(drop=True), pd.DataFrame(rec)], axis=1)
    res.to_parquet(out / "scored.parquet"); print(res.groupby("split")[["r0", "score", "L1", "L2", "L3", "svg_chars"]].mean())


def summarize(name):
    f = D / "eval" / name / "scored.parquet"
    if not f.exists(): return None
    r = pd.read_parquet(f)
    row = {"model": name}
    for sp in ("train", "test"):
        g = r[r.split == sp]
        row.update({f"{sp}_score": g.score.mean(), f"{sp}_se": g.groupby("seed_id").score.mean().std() / np.sqrt(g.seed_id.nunique())})
    v = r[r.r0]
    row.update({"valid": r.r0.mean(), "L1": r.L1.mean(), "L2": r.L2.mean(), "L3": r.L3.mean(), "raw_pass": r.passed.map(np.mean).mean(),
                "chars_mean": v.svg_chars.mean(), "chars_med": v.svg_chars.median(), "tokens_mean": r.n_tokens.mean(), "truncated": r.truncated.mean(), "text_frac": v.has_text.mean(), "path_frac": (v.n_path > 0).mean()})
    return row


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "gen": gen(*sys.argv[2:])
    elif c == "judge": judge_stage(*sys.argv[2:])
    elif c == "report":
        rows = [x for x in (summarize(n) for n in sys.argv[2:]) if x]
        print(pd.DataFrame(rows).round(3).to_markdown(index=False))
