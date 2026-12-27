"""GRPO of an SVG policy with the 0.8B readability judge (v3_10k LoRA) as the only reward: R = P(yes) on the concept-readability item;
no <svg> / unrenderable / blank = 0. Judge runs in the trainer process. MLflow :5000, experiment ruler_grpo_judge08.

  ruler_rl08.py train  --policy P --run NAME [--steps 100]
  ruler_rl08.py gen    --policy P --tag before [--split eval] [--n 4]   -> data/ruler/rl08/eval/<tag>/*.svg|png + rows.jsonl
  ruler_rl08.py score  --tag before                                     -> adds p08 (0.8B judge)
  ruler_rl08.py score27 --tag before                                    -> adds p27 (needs the 27B server on :8098; not used in training)"""
import argparse, io, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]; sys.path.insert(0, str(ROOT / "src"))
D = ROOT / "data/ruler/rl08"; ADAPTER = Path(os.environ.get("JUDGE08_ADAPTER", ROOT / "data/ruler/pairjudge/listwise_v3_10k/adapter"))
GROUPS = ("similar", "furniture", "scene")


def prompts(split):
    return [r for r in map(json.loads, (D / "prompts.jsonl").open()) if r["split"] == split]


def messages(r):
    from svg_drawer.generative_svg.teacher.client import load_prompt
    return [{"role": "system", "content": load_prompt("svg.policy")}, {"role": "user", "content": r["instruction"]}]


class Judge08:
    def __init__(self):
        import torch
        from peft import PeftModel
        from ruler_train_pairjudge import Judge
        J = Judge("Qwen/Qwen3.5-0.8B", 0, 1000, "cuda")
        J.model = PeftModel.from_pretrained(J.model, str(ADAPTER)).merge_and_unload().eval()
        self.J, self.torch = J, torch

    def __call__(self, png, instruction, items):
        from svg_drawer.generative_svg.rl.ruler_judge import is_blank
        if png is None or is_blank(png): return 0.0
        with self.torch.no_grad():
            return float(self.torch.sigmoid(self.J.z(io.BytesIO(png), {"instruction": instruction, "items": items}, 1)))


def train(a):
    import mlflow, numpy as np, torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer
    from svg_drawer.generative_svg.rl.rewards import extract_svg
    from svg_drawer.generative_svg.rl.rollout2 import make_rollout
    from svg_drawer.common.seeds.render import Renderer
    mlflow.set_tracking_uri("http://127.0.0.1:5000"); mlflow.set_experiment("ruler_grpo_judge08")
    rows = [{"prompt": messages(r), "rid": r["id"], "group": r["group"], "instruction": r["instruction"], "items_json": json.dumps(r["items"])} for r in prompts("train")]
    judge = Judge08(); renderer = Renderer(8, 1000, "#ffffff"); run_dir = D / a.run; run_dir.mkdir(parents=True, exist_ok=True); st = {"calls": 0}

    def reward(prompts, completions, rid, group, instruction, items_json, killed=None, **kw):
        t0 = time.time()
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        svgs = [extract_svg(t) for t in texts]; idx = [i for i, s in enumerate(svgs) if s]
        pngs = dict(zip(idx, renderer.render_many([svgs[i] for i in idx]))) if idx else {}
        out = [judge(pngs.get(i), instruction[i], json.loads(items_json[i])) for i in range(len(texts))]
        st["calls"] += 1; ok = [i for i in idx if pngs.get(i) is not None]
        m = {"reward/mean": float(np.mean(out)), "reward/valid_frac": len(ok) / len(out), "time/reward_s": time.time() - t0, "mem/peak_alloc_gb": torch.cuda.max_memory_allocated() / 1e9}
        if ok: m["reward/mean_valid"] = float(np.mean([out[i] for i in ok]))
        for g in GROUPS:
            v = [out[i] for i in range(len(out)) if group[i] == g]
            if v: m[f"reward/{g}"] = float(np.mean(v))
        try: mlflow.log_metrics(m, step=st["calls"])
        except Exception as e: print("mlflow", e, flush=True)
        print(f"[reward {st['calls']}] mean {m['reward/mean']:.3f} valid {len(ok)}/{len(out)} {m['time/reward_s']:.1f}s peak {m['mem/peak_alloc_gb']:.1f}GB", flush=True)
        with (run_dir / "rewards.jsonl").open("a") as f:
            for i in range(len(out)):
                f.write(json.dumps({"call": st["calls"], "rid": rid[i], "r": round(out[i], 4), "len": len(texts[i]), "valid": i in ok}) + "\n")
        if st["calls"] == 1 or st["calls"] % 20 == 0:
            dd = run_dir / f"step{st['calls']:04d}"; dd.mkdir(exist_ok=True)
            for i in ok[::max(1, len(ok) // 16)]:
                (dd / f"{rid[i]}_{i}_r{out[i]:.2f}.png").write_bytes(pngs[i])
        return out

    args = GRPOConfig(output_dir=str(run_dir), learning_rate=a.lr, beta=0.0, loss_type="grpo", scale_rewards="group", entropy_coef=1e-3,
        num_generations=a.group, per_device_train_batch_size=1, gradient_accumulation_steps=a.group * a.pps, use_liger_kernel=True,
        max_completion_length=a.cap, temperature=1.0, max_steps=a.steps, num_train_epochs=1000, bf16=True, gradient_checkpointing=True,
        chat_template_kwargs={"enable_thinking": False}, seed=0, use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=a.vllm_mem,
        vllm_max_model_length=a.cap + 1024, save_steps=25, logging_steps=1, report_to="mlflow", run_name=a.run)
    tr = GRPOTrainer(model=a.policy, reward_funcs=reward, rollout_func=make_rollout(a.cap // 2, a.cap, dump=str(run_dir / "killed.txt")), args=args,
                     train_dataset=Dataset.from_list(rows), peft_config=LoraConfig(r=64, lora_alpha=128, target_modules="all-linear", task_type="CAUSAL_LM"))
    ck = sorted(run_dir.glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[1]))
    tr.train(resume_from_checkpoint=str(ck[-1]) if ck else None)
    tr.save_model(str(run_dir / "final")); renderer.close()


def gen(a):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from svg_drawer.generative_svg.rl.rewards import extract_svg
    from svg_drawer.common.seeds.render import Renderer
    out = D / "eval" / a.tag; out.mkdir(parents=True, exist_ok=True)
    R = prompts(a.split)[:: a.stride]; tok = AutoTokenizer.from_pretrained(a.policy)
    ids = [tok.apply_chat_template(messages(r), add_generation_prompt=True, tokenize=False, enable_thinking=False) for r in R]
    llm = LLM(model=a.policy, max_model_len=a.cap + 1024, gpu_memory_utilization=0.6, limit_mm_per_prompt={"image": 0, "video": 0}, seed=1)
    t0 = time.time(); res = llm.generate(ids, SamplingParams(n=a.n, temperature=1.0, max_tokens=a.cap)); gen_s = time.time() - t0
    rows, svgs = [], []
    for r, o in zip(R, res):
        for k, c in enumerate(o.outputs):
            rows.append({"name": f"{r['id']}_{k}", "rid": r["id"], "group": r["group"], "instruction": r["instruction"], "items": r["items"], "tokens": len(c.token_ids), "cut": c.finish_reason == "length"}); svgs.append(extract_svg(c.text))
    ren = Renderer(8, 1000, "#ffffff"); idx = [i for i, s in enumerate(svgs) if s]; pngs = dict(zip(idx, ren.render_many([svgs[i] for i in idx]))); ren.close()
    for i, row in enumerate(rows):
        row["valid"] = pngs.get(i) is not None
        if row["valid"]:
            (out / f"{row['name']}.png").write_bytes(pngs[i]); (out / f"{row['name']}.svg").write_text(svgs[i])
    save(a.tag, rows)
    import numpy as np
    print(f"GEN {a.tag} n={len(rows)} valid={np.mean([r['valid'] for r in rows]):.3f} cut={np.mean([r['cut'] for r in rows]):.3f} tokens mean={np.mean([r['tokens'] for r in rows]):.0f} median={np.median([r['tokens'] for r in rows]):.0f} gen_s={gen_s:.0f}", flush=True)


def load(tag): return [json.loads(l) for l in (D / "eval" / tag / "rows.jsonl").open()]
def save(tag, rows): (D / "eval" / tag / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def png_of(tag, r):
    p = D / "eval" / tag / f"{r['name']}.png"
    return p.read_bytes() if r["valid"] else None


def score(a):
    J = Judge08(); rows = load(a.tag)
    for r in rows: r["p08"] = J(png_of(a.tag, r), r["instruction"], r["items"])
    save(a.tag, rows); summary(a.tag, rows)


def score27(a):
    import concurrent.futures as cf
    from ruler_eval_pairjudge import ask_27b
    from svg_drawer.generative_svg.rl.ruler_judge import is_blank
    rows = load(a.tag)

    def one(r):
        png = png_of(a.tag, r)
        return 0.0 if png is None or is_blank(png) else ask_27b(png, r["instruction"], r["items"][0])
    with cf.ThreadPoolExecutor(2) as ex:
        for r, p in zip(rows, ex.map(one, rows)): r["p27"] = p
    save(a.tag, rows); summary(a.tag, rows)


def summary(tag, rows):
    import numpy as np
    from scipy.stats import spearmanr
    out = {}
    for g in (*GROUPS, None):
        L = [r for r in rows if g is None or r["group"] == g]
        if not L: continue
        m = {"n": len(L), "valid": round(float(np.mean([r["valid"] for r in L])), 3)}
        for k in ("p08", "p27"):
            if k in L[0]: m[k] = round(float(np.mean([r[k] for r in L if r[k] is not None])), 3)
        by = {}
        for r in L: by.setdefault(r["rid"], []).append(r)
        if "p08" in L[0]:
            m["p08_within_prompt_std"] = round(float(np.mean([np.std([r["p08"] for r in v]) for v in by.values()])), 3)
        if "p27" in L[0] and "p08" in L[0]:
            V = [r for r in L if r["valid"] and r["p27"] is not None]
            m["spearman_valid"] = round(float(spearmanr([r["p08"] for r in V], [r["p27"] for r in V])[0]), 3)
            agree = [np.sign(x["p08"] - y["p08"]) == np.sign(x["p27"] - y["p27"]) for v in by.values() for i, x in enumerate(v) for y in v[i + 1:]
                     if x["p27"] is not None and y["p27"] is not None and abs(x["p27"] - y["p27"]) > 0.2]
            m["within_prompt_pair_agreement"] = [round(float(np.mean(agree)), 3) if agree else None, len(agree)]
        out[g or "all"] = m
    print("SUMMARY", tag, json.dumps(out), flush=True)
    (D / "eval" / tag / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["train", "gen", "score", "score27"])
    ap.add_argument("--policy", default=str(ROOT / "data/checkpoints/sft_cs_50k/merged")); ap.add_argument("--run", default="test1"); ap.add_argument("--tag", default="before")
    ap.add_argument("--split", default="eval"); ap.add_argument("--n", type=int, default=4); ap.add_argument("--stride", type=int, default=1); ap.add_argument("--cap", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=100); ap.add_argument("--pps", type=int, default=8); ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-6); ap.add_argument("--vllm-mem", type=float, default=0.2)
    a = ap.parse_args(); os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
    globals()[a.cmd](a)
