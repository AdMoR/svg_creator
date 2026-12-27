"""Controlled comparison on held-out coarse prompts (set C_coarse): SFT vs GRPO-coarse adapter.
usage: rl_eval_coarse.py merge <adapter_dir> <out_dir> | gen <name> <model> | score
 gen: 200 prompts x N samples, temp 1.0, cap 11000, no loop killing (same for both) ; score: judge v8 reward components per sample."""
import sys, io
from pathlib import Path
import pandas as pd
from svg_drawer.common.config import load_config
cfg = load_config(); OUT = Path("data/rl/eval_coarse"); OUT.mkdir(parents=True, exist_ok=True); N = 2

def merge():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    base = "data/checkpoints/sft_cs_50k/merged"; ad, out = sys.argv[2:4]
    m = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16); w0 = m.model.language_model.layers[3].mlp.down_proj.weight.clone()
    m = PeftModel.from_pretrained(m, ad).merge_and_unload()
    d = float((m.model.language_model.layers[3].mlp.down_proj.weight - w0).float().norm() / w0.float().norm()); print('relative weight change layer3 down_proj:', d); assert d > 1e-4, 'adapter not applied'
    m.save_pretrained(out); AutoTokenizer.from_pretrained(base).save_pretrained(out); print("merged ->", out)

def gen():
    from vllm import LLM, SamplingParams
    from svg_drawer.generative_svg.teacher.client import load_prompt
    name, model = sys.argv[2:4]
    d = pd.read_parquet("data/rl/C_coarse.parquet"); sys_p = load_prompt("svg.policy")
    llm = LLM(model, gpu_memory_utilization=0.7, max_model_len=12500, seed=0)
    msgs = [[{"role": "system", "content": sys_p}, {"role": "user", "content": r.description}] for r in d.itertuples() for _ in range(N)]
    meta = [(r.seed_id, r.subject, r.description, k) for r in d.itertuples() for k in range(N)]
    outs = llm.chat(msgs, SamplingParams(temperature=1.0, max_tokens=11000, seed=7), chat_template_kwargs={"enable_thinking": False})
    rows = [dict(seed_id=s, subject=sub, caption=c, k=k, completion=o.outputs[0].text, n_tokens=len(o.outputs[0].token_ids), truncated=o.outputs[0].finish_reason == "length")
            for (s, sub, c, k), o in zip(meta, outs)]
    pd.DataFrame(rows).to_parquet(OUT / f"gen_{name}.parquet"); print("generated", len(rows))

def score():
    from svg_drawer.judge.pointwise.infer import Judge
    from svg_drawer.generative_svg.rl.coarse_reward import INCOMPLETE, INVALID, combine, load_tau_neg, statements
    from svg_drawer.generative_svg.rl.rewards import extract_svg
    from svg_drawer.generative_svg.rl.rollout2 import open_path_cmds
    from svg_drawer.common.seeds.render import Renderer
    jd = "data/checkpoints/judge_v8"; judge = Judge(cfg["judge"]["model"], adapter=jd, batch_size=32); judge.model = judge.model.merge_and_unload().eval()
    tau = load_tau_neg(jd); rend = Renderer(6, cfg["render"]["size"], cfg["render"]["background"], cfg["render"]["timeout_s"])
    for f in sorted(OUT.glob("gen_*.parquet")):
        g = pd.read_parquet(f); svgs = [extract_svg(t) for t in g.completion]; idx = [i for i, s in enumerate(svgs) if s]
        pngs = dict(zip(idx, rend.render_many([svgs[i] for i in idx]))); ok = [i for i in idx if pngs.get(i) is not None]
        stm = {i: statements(g.subject[i], g.caption[i]) for i in ok}
        probs = judge.p_yes([pngs[i] for i in ok for _ in stm[i]], [s for i in ok for s in stm[i]]) if ok else []
        reward = [INCOMPLETE if (svgs[i] is None and "</svg" not in g.completion[i].lower()) else INVALID for i in range(len(g))]
        comp = {}; k = 0
        for i in ok:
            r, info = combine(probs[k:k + 7], tau); k += 7; reward[i] = r; comp[i] = info
        g["reward"] = reward; g["valid"] = [i in comp for i in range(len(g))]
        for key in ("pos", "neg", "cap", "unrec", "chaos", "speckle"): g[key] = [comp[i][key] if i in comp else None for i in range(len(g))]
        for j in range(3): g[f"c{j+1}"] = [comp[i]["c"][j] if i in comp else None for i in range(len(g))]
        g["path_cmds_max"] = [max([len(__import__("re").findall(r"[MmLlHhVvCcSsQqTtAaZz]", m)) for m in __import__("re").findall(r' d="([^"]*)"', s)] or [0]) if s else None for s in svgs]
        g["n_paths"] = [s.count("<path") if s else None for s in svgs]
        g.drop(columns=["completion"]).assign(png=[pngs.get(i) for i in range(len(g))]).to_parquet(OUT / f"scored_{f.stem[4:]}.parquet")
        v = g[g.valid]
        print(f"== {f.stem[4:]}: n={len(g)} valid={g.valid.mean():.3f} incomplete={(g.reward == INCOMPLETE).mean():.3f} mean_len={g.n_tokens.mean():.0f} mean_reward={g.reward.mean():.3f}")
        print("   valid-only: " + " ".join(f"{c}={v[c].astype(float).mean():.3f}" for c in ["reward", "pos", "cap", "c1", "c2", "c3", "neg", "unrec", "chaos", "speckle", "n_paths", "path_cmds_max"]))
    rend.close()

if __name__ == "__main__":
    {"merge": merge, "gen": gen, "score": score}[sys.argv[1]]()
