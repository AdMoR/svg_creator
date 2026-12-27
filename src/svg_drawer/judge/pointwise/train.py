"""P4: LoRA SFT of the judge. Single answer token; loss only on that token. Early stopping on val balanced accuracy."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np

from .dataset import balance, load_pairs
from .evaluate import evaluate_judge
from .infer import Judge


def train_judge(cfg: dict, p3_run: str, epochs: int = 2, lr: float = 1e-4, r: int = 16, bs: int = 8, accum: int = 4, out_name: str = "judge_v1", init_adapter: str | None = None) -> Path:
    import mlflow
    import torch
    from peft import LoraConfig, get_peft_model

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(f"{cfg['mlflow']['experiment_prefix']}/p4_judge")
    p3 = Path(cfg["data_dir"]) / "p3" / p3_run
    train, val = balance(load_pairs(p3, "train")), load_pairs(p3, "val")
    judge = Judge(cfg["judge"]["model"], batch_size=bs)
    base_eval = evaluate_judge(judge, val)  # untuned baseline, same prompt/data
    if init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(judge.model, init_adapter, is_trainable=True)
    else:
        model = get_peft_model(judge.model, LoraConfig(r=r, lora_alpha=2 * r, target_modules="all-linear", task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    judge.model = model
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    out_dir = Path(cfg["data_dir"]) / "checkpoints" / out_name
    best, best_tau = -1.0, 0.5
    with mlflow.start_run(run_name=out_name):
        mlflow.log_params({"epochs": epochs, "lr": lr, "lora_r": r, "n_train": len(train), "p3_run": p3_run})
        mlflow.log_metrics({f"baseline/{k}": v for k, v in base_eval.items() if not k.startswith("acc/")})
        step = 0
        for ep in range(epochs):
            model.train()
            idx = list(range(len(train))); random.Random(ep).shuffle(idx)
            for b in range(0, len(idx), bs):
                rows = train.iloc[idx[b:b + bs]]
                pngs = [open(p, "rb").read() for p in rows.image_path]
                inp = judge.build_inputs(pngs, rows.statement.tolist()).to("cuda")
                logits = model(**inp).logits[:, -1, :].float()
                tgt = torch.tensor([judge.yes[0] if l else judge.no[0] for l in rows.label], device="cuda")
                loss = torch.nn.functional.cross_entropy(logits, tgt) / accum
                loss.backward()
                step += 1
                if step % accum == 0:
                    opt.step(); opt.zero_grad()
                    mlflow.log_metric("train_loss", loss.item() * accum, step=step // accum)
            model.eval()
            ev = evaluate_judge(judge, val)
            mlflow.log_metrics({f"val/{k}": v for k, v in ev.items() if not k.startswith("acc/")}, step=ep)
            if ev["balanced_acc"] > best:
                best, best_tau = ev["balanced_acc"], ev["tau"]
                model.save_pretrained(out_dir)
                (out_dir / "tau.txt").write_text(str(best_tau))
        mlflow.log_metrics({"best_val_balanced_acc": best, "tau": best_tau})
        mlflow.log_artifacts(str(out_dir), "adapter")
    return out_dir
