"""GRPO on instance-aware rubric rewards (RULER, arXiv 2609.25270), small policy, frozen VLM judge behind an HTTP server.

Policy: Qwen3.5-0.8B (base, no SFT). Prompts: captions with a pre-written 6-item rubric each (ruler/rubrics/train.jsonl).
Reward: R = sum(w_i s_i)/sum(w_i) from the judge; no <svg> / unrenderable / blank = 0. No KL term, group-normalised advantages,
clipped GRPO loss, temperature 1.0, entropy bonus 0.001, 8 rollouts per prompt (paper settings). Differences are listed in ruler/README.md."""
from __future__ import annotations

import glob
import json
import os
import time
from pathlib import Path

from svg_drawer.common.seeds.render import Renderer
from svg_drawer.generative_svg.teacher.client import load_prompt
from .ruler_judge import RulerJudge
from .rewards import extract_svg
from .rollout2 import make_rollout


def load_rubrics(path: str | Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).open()]


def train(rubrics: str, policy_model: str, run_name: str, out_dir: str, judge_url: str = "http://127.0.0.1:8098/v1/chat/completions",
          lr: float = 5e-6, group: int = 8, prompts_per_step: int = 16, max_steps: int = 200, max_completion: int = 4096, rank: int = 64,
          full_ft: bool = False, entropy_coef: float = 1e-3, vllm_mem: float = 0.15, judge_workers: int = 16, render_size: int = 512,
          dump_every: int = 10, save_steps: int = 25, liger: bool = True, seed: int = 0):
    import mlflow
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{out_dir}/mlflow.db")); mlflow.set_experiment("ruler_grpo")
    rows_src = load_rubrics(rubrics); sys_p = load_prompt("svg.policy")
    rows = [{"prompt": [{"role": "system", "content": sys_p}, {"role": "user", "content": r.get("user_prompt") or r["instruction"]}], "rid": r["id"], "instruction": r["instruction"],
             "items_json": json.dumps(r["items"])} for r in rows_src]
    judge = RulerJudge(judge_url, workers=judge_workers)
    renderer = Renderer(8, render_size, "#ffffff", 2.0)
    st = {"calls": 0}
    run_dir = Path(out_dir) / run_name; run_dir.mkdir(parents=True, exist_ok=True)

    def ruler_reward(prompts, completions, rid, instruction, items_json, killed=None, **kw):
        t0 = time.time()
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        svgs = [extract_svg(t) for t in texts]
        idx = [i for i, s in enumerate(svgs) if s]
        pngs = dict(zip(idx, renderer.render_many([svgs[i] for i in idx]))) if idx else {}
        ok = [i for i in idx if pngs.get(i) is not None]
        t1 = time.time()
        det = judge.score_many([pngs[i] for i in ok], [instruction[i] for i in ok], [json.loads(items_json[i]) for i in ok], detail=True) if ok else []
        t2 = time.time()
        out = [0.0] * len(texts); fail = 0; item_s = {}
        for i, (r, s, raw) in zip(ok, det):
            if r is None: fail += 1; r = 0.0
            out[i] = r; item_s[i] = s
        st["calls"] += 1
        valid = [out[i] for i in ok]
        m = {"reward/mean": sum(out) / len(out), "reward/valid_frac": len(ok) / len(out), "reward/judge_fail_frac": fail / len(out),
             "reward/mean_valid": (sum(valid) / len(valid)) if valid else 0.0, "reward/no_svg_frac": 1 - len(idx) / len(out),
             "reward/clipped_frac": sum(1 for i in range(len(texts)) if svgs[i] is None and "</svg" not in texts[i].lower()) / len(out),
             "reward/loop_killed_frac": (sum(killed) / len(killed)) if killed else 0.0, "time/render_s": t1 - t0, "time/judge_s": t2 - t1,
             "mem/peak_alloc_gb": torch.cuda.max_memory_allocated() / 1e9}
        try: mlflow.log_metrics(m, step=st["calls"])
        except Exception: pass
        print(f"[reward {st['calls']}] mean {m['reward/mean']:.3f} valid {len(ok)}/{len(out)} judge_fail {fail} render {t1 - t0:.1f}s judge {t2 - t1:.1f}s peak {m['mem/peak_alloc_gb']:.1f}GB", flush=True)
        try:
            with (run_dir / "rewards.jsonl").open("a") as f:
                f.write(json.dumps({"call": st["calls"], **{k: round(v, 4) for k, v in m.items()}}) + "\n")
            if st["calls"] % dump_every == 0 or st["calls"] == 1:
                dd = run_dir / f"step{st['calls']:04d}"; dd.mkdir(exist_ok=True)
                order = sorted(ok, key=lambda i: out[i], reverse=True); pick = list(dict.fromkeys(order[:4] + order[len(order) // 2:len(order) // 2 + 2] + order[-2:]))
                lines = []
                for k, i in enumerate(pick):
                    (dd / f"{k:02d}_r{out[i]:.2f}.png").write_bytes(pngs[i]); (dd / f"{k:02d}.svg").write_text(svgs[i])
                    lines.append(f"{k:02d} R={out[i]:.3f} items={item_s.get(i)} instruction={instruction[i]!r}")
                (dd / "info.txt").write_text("\n".join(lines))
        except Exception as e: print("dump failed", e, flush=True)
        return out

    args = GRPOConfig(
        output_dir=str(run_dir), learning_rate=lr if not full_ft else min(lr, 1e-6), beta=0.0, loss_type="grpo", scale_rewards="group", entropy_coef=entropy_coef,
        num_generations=group, per_device_train_batch_size=1, gradient_accumulation_steps=group * prompts_per_step, use_liger_kernel=liger,
        max_completion_length=max_completion, temperature=1.0, max_steps=max_steps, num_train_epochs=1000, bf16=True, gradient_checkpointing=True,
        chat_template_kwargs={"enable_thinking": False}, seed=seed,
        use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=vllm_mem, vllm_max_model_length=max_completion + 1024,
        save_steps=save_steps, logging_steps=1, report_to="mlflow", run_name=run_name,
    )
    trainer = GRPOTrainer(model=policy_model, reward_funcs=ruler_reward, rollout_func=make_rollout(2048, max_completion, dump=str(run_dir / "killed.txt")), args=args,
                          train_dataset=Dataset.from_list(rows),
                          peft_config=None if full_ft else LoraConfig(r=rank, lora_alpha=2 * rank, target_modules="all-linear", task_type="CAUSAL_LM"))
    ck = sorted(glob.glob(str(run_dir / "checkpoint-*")), key=lambda x: int(x.rsplit("-", 1)[1]))
    trainer.train(resume_from_checkpoint=ck[-1] if ck else None)
    trainer.save_model(str(run_dir / "final")); renderer.close()
