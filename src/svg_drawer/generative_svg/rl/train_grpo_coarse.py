"""Stage-1 coarse GRPO: prompts = captions (set A), reward = free-text judge statements (tier ladder + caption) minus
hierarchical negatives (coarse_reward.py). Judge v8 in bf16 (merged adapter), resident; renders on CPU."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from svg_drawer.judge.pointwise.infer import Judge
from svg_drawer.common.seeds.render import Renderer
from svg_drawer.generative_svg.teacher.client import load_prompt
from .coarse_reward import INCOMPLETE, INVALID, combine, load_tau_neg, statements
from .rewards import extract_svg
from .rollout2 import make_rollout
from .rollout_logging import log_rollout


def train(cfg: dict, policy_model: str, judge_dir: str, run_name: str, lr: float = 5e-6, group: int = 8, prompts_per_step: int = 8,
          max_steps: int = 300, max_completion: int = 11000, rank: int = 64, beta: float = 0.0, vllm_mem: float = 0.35,
          dump_every: int = 25, save_steps: int = 50, n_prompts: int = 8000, liger: bool = True, cap1: int = 4096):
    import mlflow
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    import os; mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"])); mlflow.set_experiment(f"{cfg['mlflow']['experiment_prefix']}/p5_grpo_coarse")
    d = pd.read_parquet(Path(cfg["data_dir"]) / "rl" / "A.parquet").head(n_prompts)
    sys_p = load_prompt("svg.policy")
    rows = [{"prompt": [{"role": "system", "content": sys_p}, {"role": "user", "content": r.description}], "seed_id": r.seed_id,
             "subject": r.subject, "caption": r.description} for r in d.itertuples()]
    judge = Judge(cfg["judge"]["model"], adapter=judge_dir, batch_size=32); judge.model = judge.model.merge_and_unload().eval()   # bf16, no quantization
    tau_neg = load_tau_neg(judge_dir)
    renderer = Renderer(6, cfg["render"]["size"], cfg["render"]["background"], cfg["render"]["timeout_s"])
    st = {"calls": 0}

    def coarse_reward(prompts, completions, subject, caption, seed_id, killed=None, **kw):
        t0 = time.time()
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        svgs = [extract_svg(t) for t in texts]
        idx = [i for i, s in enumerate(svgs) if s]
        pngs = dict(zip(idx, renderer.render_many([svgs[i] for i in idx]))) if idx else {}
        t1 = time.time()
        ok = [i for i in idx if pngs.get(i) is not None]
        stm = {i: statements(subject[i], caption[i]) for i in ok}
        flat_png = [pngs[i] for i in ok for _ in stm[i]]; flat_st = [s for i in ok for s in stm[i]]
        probs = judge.p_yes(flat_png, flat_st) if ok else []
        t2 = time.time()
        # never closed (loop-killed or clipped) -> INCOMPLETE (-0.6, below a noise image); closed but unrenderable -> INVALID (-0.5)
        out, infos, k = [INCOMPLETE if (svgs[i] is None and '</svg' not in texts[i].lower()) else INVALID for i in range(len(texts))], {}, 0
        for i in ok:
            n = len(stm[i]); r, info = combine(probs[k:k + n], tau_neg); k += n; out[i] = r; infos[i] = info
        st["calls"] += 1
        m = {"reward/valid_frac": len(ok) / len(texts), "reward/loop_killed_frac": (sum(killed) / len(texts)) if killed else 0.0, "reward/clipped_frac": sum(1 for i in range(len(texts)) if svgs[i] is None and "</svg" not in texts[i].lower()) / len(texts), "time/render_s": t1 - t0, "time/judge_s": t2 - t1,
             "mem/peak_alloc_gb": torch.cuda.max_memory_allocated() / 1e9, "mem/reserved_gb": torch.cuda.memory_reserved() / 1e9}
        if infos:
            for key in ("pos", "neg"): m[f"reward/{key}"] = sum(v[key] for v in infos.values()) / len(infos)
            for key in ("unrec", "chaos", "speckle"): m[f"reward/{key}_rate"] = sum(v[key] for v in infos.values()) / len(infos)
        try: mlflow.log_metrics(m, step=st["calls"])
        except Exception: pass
        print(f"[reward call {st['calls']}] n={len(texts)} valid={len(ok)} render {t1 - t0:.1f}s judge {t2 - t1:.1f}s peak {m['mem/peak_alloc_gb']:.1f}GB reserved {m['mem/reserved_gb']:.1f}GB", flush=True)
        if st["calls"] % dump_every == 0 or st["calls"] == 1:
            try:
                dd = Path(cfg["data_dir"]) / "rl" / run_name / f"step{st['calls']:04d}"; dd.mkdir(parents=True, exist_ok=True)
                order = sorted(ok, key=lambda i: out[i], reverse=True); pick = order[:4] + order[len(order) // 2: len(order) // 2 + 4] + sorted(ok, key=lambda i: out[i])[:2]
                lines = []
                for r_, i in enumerate(dict.fromkeys(pick)):
                    (dd / f"{r_:02d}_r{out[i]:+.2f}.png").write_bytes(pngs[i]); (dd / f"{r_:02d}.svg").write_text(svgs[i])
                    lines.append(f"{r_:02d} reward={out[i]:+.3f} subject={subject[i]!r} caption={caption[i]!r} {infos[i]}")
                (dd / "info.txt").write_text("\n".join(lines))
            except Exception as e: print("dump failed", e, flush=True)
        return out

    args = GRPOConfig(
        output_dir=str(Path(cfg["data_dir"]) / "checkpoints" / run_name), learning_rate=lr, beta=beta,
        num_generations=group, per_device_train_batch_size=1, gradient_accumulation_steps=group * prompts_per_step, use_liger_kernel=liger,
        max_completion_length=max_completion, temperature=1.0, num_train_epochs=100, max_steps=max_steps, bf16=True, gradient_checkpointing=True,
        use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=vllm_mem, vllm_max_model_length=max_completion + 1024,
        save_steps=save_steps, logging_steps=1, report_to="mlflow", run_name=run_name,
    )
    trainer = GRPOTrainer(model=policy_model, reward_funcs=coarse_reward, rollout_func=make_rollout(cap1 // 2, max_completion, dump="data/rl_killed_dump.txt"), args=args, train_dataset=Dataset.from_list(rows),
                          peft_config=LoraConfig(r=rank, lora_alpha=2 * rank, target_modules="all-linear", task_type="CAUSAL_LM"))
    import glob
    ck = sorted(glob.glob(str(Path(args.output_dir) / 'checkpoint-*')), key=lambda x: int(x.rsplit('-', 1)[1]))
    trainer.train(resume_from_checkpoint=ck[-1] if ck else None); trainer.save_model(str(Path(args.output_dir) / "final")); renderer.close()
