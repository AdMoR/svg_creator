"""25 samples per prompt at one fixed setting. usage: hr_passk.py gen <name> <model_path|base> <cfg.json> [n_prompts] [k]"""
import json, sys
from pathlib import Path
import pandas as pd
from svg_drawer.common.config import load_config
cfg = load_config(); D = Path(cfg["data_dir"]) / "hr"
def main():
    from vllm import LLM, SamplingParams
    name, model, cfgfile = sys.argv[2:5]; NP = int(sys.argv[5]) if len(sys.argv) > 5 else 60; K = int(sys.argv[6]) if len(sys.argv) > 6 else 25
    from svg_drawer.generative_svg.teacher.client import load_prompt
    c = json.load(open(cfgfile))[0]
    d = pd.read_parquet(D / "dataset.parquet"); d = d[d.split == "train"].sample(120, random_state=0).iloc[:NP]
    llm = LLM(cfg["policy"]["model"] if model == "base" else model, gpu_memory_utilization=0.6, max_model_len=c["max_tokens"] + 1024, seed=0)
    sys_p = load_prompt("svg.policy"); msgs, sps, meta = [], [], []
    for r in d.itertuples():
        for k in range(K):
            msgs.append([{"role": "system", "content": sys_p}, {"role": "user", "content": r.instruction}])
            sps.append(SamplingParams(seed=1000 + k, **c)); meta.append((r.seed_id, r.split, k))
    outs = llm.chat(msgs, sps, chat_template_kwargs={"enable_thinking": False})
    rows = [{"seed_id": s, "split": sp, "k": k, "cfg_id": 0, **c, "completion": o.outputs[0].text, "n_tokens": len(o.outputs[0].token_ids),
             "truncated": o.outputs[0].finish_reason == "length"} for (s, sp, k), o in zip(meta, outs)]
    out = D / "eval" / f"grid_{name}"; out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out / "outputs.parquet"); print("generated", len(rows))

if __name__ == "__main__":
    main()
