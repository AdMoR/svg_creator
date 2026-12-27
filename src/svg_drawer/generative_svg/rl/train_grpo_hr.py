"""GRPO on the hierarchical rubric dataset (train half). Reward = hierarchical judge score (children only count if their
parent chain passes), 0 if the SVG does not render, minus a <text> penalty. Judge: frozen judge adapter, in-process."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from svg_drawer.judge.hrubric.score import hier_score
from svg_drawer.judge.pointwise.infer import Judge
from svg_drawer.common.seeds.render import Renderer
from svg_drawer.generative_svg.teacher.client import load_prompt
from .rewards import _TEXT, extract_svg
from .rollout_logging import log_rollout


def train(cfg: dict, policy_model: str, judge_adapter: str, run_name: str, lr: float = 1e-5, group: int = 8, prompts_per_step: int = 8,
          max_steps: int = 240, text_penalty: float = 0.3, trace_every: int = 20, save_steps: int = 40, beta: float = 0.0):
    import mlflow
    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(f"{cfg['mlflow']['experiment_prefix']}/p5_grpo_hr")
    d = pd.read_parquet(Path(cfg["data_dir"]) / "hr" / "dataset.parquet")
    d = d[d.split == "train"]
    sys_p = load_prompt("svg.policy")
    rows = [{"prompt": [{"role": "system", "content": sys_p}, {"role": "user", "content": r.instruction}], "seed_id": r.seed_id,
             "statements": list(r.statements), "parents": [int(x) for x in r.parents], "levels": [int(x) for x in r.levels]} for r in d.itertuples()]
    judge = Judge(cfg["judge"]["model"], adapter=judge_adapter)
    tau = float((Path(judge_adapter) / "tau.txt").read_text())
    renderer = Renderer(4, cfg["render"]["size"], cfg["render"]["background"], cfg["render"]["timeout_s"])
    state = {"calls": 0}

    def hier_reward(prompts, completions, statements, parents, levels, seed_id, **kw):
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        svgs = [extract_svg(t) for t in texts]
        idx = [i for i, s in enumerate(svgs) if s]
        pngs = dict(zip(idx, renderer.render_many([svgs[i] for i in idx]))) if idx else {}
        out, infos = [], []
        for i in range(len(texts)):
            png = pngs.get(i)
            if png is None:
                out.append(0.0); infos.append({"r0": False}); continue
            probs = judge.p_yes([png] * len(statements[i]), list(statements[i]))
            sc, info = hier_score(parents[i], [p > tau for p in probs], levels[i])
            if text_penalty and _TEXT.search(svgs[i]):
                sc = max(0.0, sc - text_penalty)
            out.append(sc); infos.append({"r0": True, "p_yes": probs, **info})
        state["calls"] += 1
        if state["calls"] % trace_every == 0:
            log_rollout(state["calls"], seed_id[0], run_name, str(prompts[0]), texts[0], pngs.get(0), list(statements[0]), infos[0], out[0])
        return out

    args = GRPOConfig(
        output_dir=str(Path(cfg["data_dir"]) / "checkpoints" / run_name), learning_rate=lr, beta=beta,
        num_generations=group, per_device_train_batch_size=group, gradient_accumulation_steps=prompts_per_step,
        max_completion_length=cfg["policy"]["grpo_max_completion"], temperature=1.0, num_train_epochs=100, max_steps=max_steps,
        bf16=True, gradient_checkpointing=True, use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=0.3, vllm_max_model_length=cfg["policy"]["grpo_max_completion"] + 1024,
        save_steps=save_steps, logging_steps=1, report_to="mlflow", run_name=run_name,
    )
    trainer = GRPOTrainer(model=policy_model, reward_funcs=hier_reward, args=args, train_dataset=Dataset.from_list(rows),
                          peft_config=LoraConfig(r=32, lora_alpha=64, target_modules="all-linear", task_type="CAUSAL_LM"))
    trainer.train()
    renderer.close()
