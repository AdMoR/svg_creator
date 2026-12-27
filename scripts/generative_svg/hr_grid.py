"""Staged grid search of inference settings on a fixed 120-prompt subset of the TRAIN half (test half untouched).
  run <model_name> <model_path|base>   stage A (temperature x repetition_penalty) -> B (top_p x min_p at best A) -> C (max_tokens 32k vs 16k at best B)
Each stage = ONE vLLM call with a SamplingParams per request, then the usual hierarchical judge-v4 scoring (separate process)."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from svg_drawer.common.config import load_config

cfg = load_config(); D = Path(cfg["data_dir"]) / "hr"; G = D / "grid"; G.mkdir(exist_ok=True)
N_PROMPTS = 120
KEYS = ["temperature", "repetition_penalty", "top_p", "min_p", "max_tokens"]
BASE_CFG = dict(temperature=0.7, repetition_penalty=1.0, top_p=1.0, min_p=0.0, max_tokens=16384)


def gen(name, model, cfgfile):
    from vllm import LLM, SamplingParams

    from svg_drawer.generative_svg.teacher.client import load_prompt

    configs = json.load(open(cfgfile))
    d = pd.read_parquet(D / "dataset.parquet"); d = d[d.split == "train"].sample(N_PROMPTS, random_state=0)
    mp = cfg["policy"]["model"] if model == "base" else model
    llm = LLM(mp, gpu_memory_utilization=0.6, max_model_len=max(c["max_tokens"] for c in configs) + 1024, seed=0)
    sys_p = load_prompt("svg.policy")
    msgs, sps, meta = [], [], []
    for ci, c in enumerate(configs):
        for r in d.itertuples():
            msgs.append([{"role": "system", "content": sys_p}, {"role": "user", "content": r.instruction}])
            sps.append(SamplingParams(seed=0, **c)); meta.append((ci, r.seed_id, r.split))
    outs = llm.chat(msgs, sps, chat_template_kwargs={"enable_thinking": False})
    rows = [{"seed_id": s, "split": sp, "k": 0, "cfg_id": ci, **configs[ci], "completion": o.outputs[0].text, "n_tokens": len(o.outputs[0].token_ids),
             "truncated": o.outputs[0].finish_reason == "length"} for (ci, s, sp), o in zip(meta, outs)]
    out = D / "eval" / f"grid_{name}"; out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out / "outputs.parquet"); print("generated", len(rows))


def stage(model_name, model_path, tag, configs):
    name = f"{model_name}_{tag}"
    cf = G / f"{name}.json"; cf.write_text(json.dumps(configs))
    py = sys.executable
    subprocess.run([py, __file__, "gen", name, model_path, str(cf)], check=True, stdout=open(G / f"{name}.gen.log", "w"), stderr=subprocess.STDOUT)
    subprocess.run([py, "scripts/generative_svg/hr_eval.py", "judge", f"grid_{name}"], check=True, stdout=open(G / f"{name}.judge.log", "w"), stderr=subprocess.STDOUT)
    r = pd.read_parquet(D / "eval" / f"grid_{name}" / "scored.parquet")
    r["passed_frac"] = r.passed.map(lambda p: sum(p) / max(len(p), 1))
    t = r.groupby(KEYS).agg(score=("score", "mean"), valid=("r0", "mean"), truncated=("truncated", "mean"), tokens=("n_tokens", "mean"),
                            chars=("svg_chars", "mean"), L1=("L1", "mean"), L2=("L2", "mean"), n=("score", "size")).reset_index()
    t["score_se"] = [r[(r[KEYS] == row[KEYS].values).all(axis=1)].score.std() / (row.n ** .5) for _, row in t.iterrows()]
    t = t.sort_values(["score", "valid"], ascending=False).reset_index(drop=True)
    t.to_parquet(G / f"{name}.parquet")
    (G / f"{name}.md").write_text(t.round(4).to_markdown(index=False)); print(f"== {name}\n", t.head(8).round(4).to_markdown(index=False), flush=True)
    return t


def run(model_name, model_path):
    A = [dict(BASE_CFG, temperature=t, repetition_penalty=rp) for t in (0.1, 0.3, 0.5, 0.7, 1.0) for rp in (1.0, 1.05, 1.1, 1.2, 1.3)]
    a = stage(model_name, model_path, "A_temp_rep", A).iloc[0]
    bestA = {k: a[k].item() if hasattr(a[k], "item") else a[k] for k in KEYS}; bestA["max_tokens"] = int(bestA["max_tokens"])
    B = [dict(bestA, top_p=tp, min_p=mp) for tp in (1.0, 0.95, 0.9, 0.8) for mp in (0.0, 0.02, 0.05, 0.1)]
    b = stage(model_name, model_path, "B_topp_minp", B).iloc[0]
    bestB = {k: b[k].item() if hasattr(b[k], "item") else b[k] for k in KEYS}; bestB["max_tokens"] = int(bestB["max_tokens"])
    stage(model_name, model_path, "C_maxlen", [dict(bestB, max_tokens=m) for m in (16384, 32768)])
    (G / f"{model_name}_best.json").write_text(json.dumps(bestB))


if __name__ == "__main__":
    if sys.argv[1] == "gen": gen(*sys.argv[2:])
    elif sys.argv[1] == "run": run(*sys.argv[2:])
