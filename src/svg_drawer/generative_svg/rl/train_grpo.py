"""P5: GRPO with TRL GrpoTrainer, custom rubric reward, judge loaded in-process (bf16, eval).

NOTE: written against TRL's GRPOTrainer API but NOT run end-to-end in the authoring session; see the review report.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from svg_drawer.judge.pointwise.infer import Judge
from svg_drawer.common.seeds.render import Renderer
from svg_drawer.generative_svg.teacher.client import load_prompt
from .rewards import extract_svg, item_weight, reward_batch
from .rollout_logging import log_rollout


def build_dataset(cfg: dict, p2_run: str, p3_run: str | None = None, n_controls: int = 2):
    from datasets import Dataset

    ann = pd.read_parquet(Path(cfg["data_dir"]) / "p2" / p2_run / "annotations.parquet")
    ann = ann[ann.split == "train"]
    sys_p = load_prompt("svg.policy")
    ctrl: dict[str, list[str]] = {}
    if p3_run:  # teacher-verified-absent statements (V2 additions / V3 flips) for this seed's own image
        pr = pd.read_parquet(Path(cfg["data_dir"]) / "p3" / p3_run / "pairs.parquet")
        pr = pr[(pr.variation_type.isin(["V2", "V3"])) & (~pr.label)]
        ctrl = {k: g.statement.tolist() for k, g in pr.groupby("seed_id")}
    rows = [{"controls": ctrl.get(r.seed_id, [])[:n_controls], "prompt": [{"role": "system", "content": sys_p}, {"role": "user", "content": r.description}],
             "seed_id": r.seed_id, "rubric": [i["text"] for i in r.rubric], "weights": [item_weight(i["category"]) for i in r.rubric]} for r in ann.itertuples()]
    return Dataset.from_list(rows)


def train(cfg: dict, p2_run: str, judge_adapter: str, lr: float = 1e-5, beta: float = 0.0, epochs: int = 3,
          group: int = 8, prompts_per_step: int = 8, controls: bool = False, p3_run: str = 'full', run_name: str | None = None, trace_every: int = 20, max_steps: int = -1, text_penalty: float = 0.0, weighted: bool = False):
    import mlflow
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    run_name = run_name or f"grpo-{time.strftime('%Y%m%d-%H%M%S')}"
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(f"{cfg['mlflow']['experiment_prefix']}/p5_grpo")
    judge = Judge(cfg["judge"]["model"], adapter=judge_adapter)
    tau = float((Path(judge_adapter) / "tau.txt").read_text())
    judge_fn = judge.as_reward_judge()
    renderer = Renderer(4, cfg["render"]["size"], cfg["render"]["background"], cfg["render"]["timeout_s"])
    state = {"calls": 0}
    use_controls = controls

    def rubric_reward(prompts, completions, rubric, seed_id, controls=None, weights=None, **kw):
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        res = reward_batch(texts, rubric, judge_fn, tau, renderer, controls if use_controls else None, text_penalty,
                           weights if weighted else None)
        state["calls"] += 1
        if state["calls"] % trace_every == 0:
            for t, rb, sid, (rw, info) in list(zip(texts, rubric, seed_id, res))[:1]:
                svg = extract_svg(t)
                log_rollout(state["calls"], sid, run_name, str(prompts[0]), t, renderer.render(svg) if svg else None, rb, info, rw)
        return [rw for rw, _ in res]

    args = GRPOConfig(
        output_dir=str(Path(cfg["data_dir"]) / "checkpoints" / run_name), learning_rate=lr, beta=beta,
        num_generations=group, per_device_train_batch_size=group, gradient_accumulation_steps=prompts_per_step,
        max_completion_length=cfg["policy"]["max_completion"], temperature=1.0, num_train_epochs=epochs,
        bf16=True, gradient_checkpointing=True, use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=0.3, vllm_max_model_length=4096,
        save_steps=50, logging_steps=1, max_steps=max_steps, report_to="mlflow", run_name=run_name,
    )
    trainer = GRPOTrainer(model=cfg["policy"]["model"], reward_funcs=rubric_reward, args=args, train_dataset=build_dataset(cfg, p2_run, p3_run if controls else None),
                          peft_config=LoraConfig(r=32, lora_alpha=64, target_modules="all-linear", task_type="CAUSAL_LM"))
    trainer.train()
    renderer.close()
