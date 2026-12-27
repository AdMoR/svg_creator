"""SFT of the policy: description -> seed SVG, LoRA on the language model, loss on the SVG tokens only.
Seeds are disjoint from the GRPO seeds. The best-val-loss adapter is merged into the base weights and saved as a full
model dir (data/checkpoints/<out_name>/merged) that GRPO and the audit load as `policy.model`."""
from __future__ import annotations

import math
import random
import shutil
import time
from pathlib import Path

import pandas as pd

from svg_drawer.generative_svg.teacher.client import load_prompt

LM_LINEAR = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|out_proj)"


def build_examples(cfg: dict, p1_run: str, max_svg_tokens: int, tok, proc, data_file: str | None = None) -> list[dict]:
    if data_file:  # parquet with seed_id, description (= instruction), svg, svg_tokens
        df = pd.read_parquet(data_file)
    else:
        p1 = Path(cfg["data_dir"]) / "p1" / p1_run
        seeds = pd.read_parquet(p1 / "seeds.parquet")
        desc = pd.read_parquet(Path(cfg["data_dir"]) / "sft" / "descriptions.parquet")
        df = seeds.merge(desc, on="seed_id")
    df = df[df.svg_tokens <= max_svg_tokens]
    sys_p = load_prompt("svg.policy")
    out = []
    for r in df.itertuples():
        msg = [{"role": "system", "content": sys_p}, {"role": "user", "content": r.description}]
        prompt = proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(r.svg + "<|im_end|>", add_special_tokens=False)["input_ids"]
        out.append({"seed_id": r.seed_id, "ids": p_ids + a_ids, "n_prompt": len(p_ids)})
    return out


TOKEN_BUDGET = 8192  # max padded tokens per micro-batch (a single longer sequence still runs alone)


def batches(ex: list[dict], bs: int, rng: random.Random):
    """Length-bucketed micro-batches (less padding), at most `bs` sequences and TOKEN_BUDGET padded tokens each, shuffled."""
    idx = sorted(range(len(ex)), key=lambda i: len(ex[i]["ids"]) + rng.random() * 64)
    bl, cur = [], []
    for i in idx:
        if cur and (len(cur) >= bs or (len(cur) + 1) * len(ex[i]["ids"]) > TOKEN_BUDGET):
            bl.append(cur); cur = []
        cur.append(i)
    if cur:
        bl.append(cur)
    rng.shuffle(bl)
    return bl


def collate(ex, ids, pad_id, device):
    import torch

    L = max(len(ex[i]["ids"]) for i in ids)
    inp = torch.full((len(ids), L), pad_id); lab = torch.full((len(ids), L), -100); att = torch.zeros((len(ids), L), dtype=torch.long)
    for k, i in enumerate(ids):
        x = ex[i]["ids"]; inp[k, :len(x)] = torch.tensor(x); att[k, :len(x)] = 1
        lab[k, ex[i]["n_prompt"]:len(x)] = torch.tensor(x[ex[i]["n_prompt"]:])
    return inp.to(device), att.to(device), lab.to(device)


def train_sft(cfg: dict, p1_run: str = "sft", epochs: int = 3, lr: float = 2e-4, r: int = 64, bs: int = 4, accum: int = 8,
              max_svg_tokens: int = 1400, out_name: str = "sft_v1", n_val: int = 150, max_steps: int = -1,
              data_file: str | None = None, n_train: int | None = None, init_model: str | None = None, keep_epochs: bool = False,
              resume_adapter: str | None = None, start_epoch: int = 0) -> Path:
    import mlflow
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(f"{cfg['mlflow']['experiment_prefix']}/p4b_sft")
    name = cfg["policy"]["model"]
    proc = AutoProcessor.from_pretrained(name); tok = proc.tokenizer
    ex = build_examples(cfg, p1_run, max_svg_tokens, tok, proc, data_file)
    ex.sort(key=lambda e: e["seed_id"])
    random.Random(0).shuffle(ex)  # fixed order: val = first n_val, train sizes are nested prefixes of the rest
    val, train = ex[:n_val], ex[n_val:][:n_train]
    model = AutoModelForImageTextToText.from_pretrained(init_model or name, dtype=torch.bfloat16).to("cuda")
    if resume_adapter:  # continue from an epoch snapshot: weights from adapter_epN, schedule offset by start_epoch epochs
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, resume_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, target_modules=LM_LINEAR, task_type="CAUSAL_LM", lora_dropout=0.0))
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(batches(train, bs, random.Random(0))) / accum); total = steps_per_epoch * epochs if max_steps < 0 else max_steps
    step0 = start_epoch * steps_per_epoch  # LR schedule position when resuming
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + step0 + 1) / 20) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s + step0) / total)))))
    out_dir = Path(cfg["data_dir"]) / "checkpoints" / out_name
    opt_file = Path(resume_adapter).parent / f"opt_ep{start_epoch}.pt" if resume_adapter else None
    if opt_file is not None and opt_file.exists():
        opt.load_state_dict(torch.load(opt_file, map_location="cuda")); print(f"loaded optimizer state {opt_file}", flush=True)
    elif resume_adapter:
        print("no optimizer state found: Adam moments restart from zero (20-step warmup is re-applied by the schedule only if step0<20)", flush=True)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    inner, head = model.base_model.model.model, model.base_model.model.lm_head

    def lm_loss(inp, att, lab, reduction):
        """CE on the answer tokens only; lm_head + CE run in 1024-token chunks (full-vocab logits for a batch do not fit in 16 GB)."""
        from torch.utils.checkpoint import checkpoint

        h = inner(input_ids=inp, attention_mask=att).last_hidden_state[:, :-1]
        tgt = lab[:, 1:]; m = tgt != -100
        hs, ts = h[m], tgt[m]
        ce = lambda hc, tc: torch.nn.functional.cross_entropy(head(hc).float(), tc, reduction="sum")
        tot = sum(checkpoint(ce, hs[i:i + 1024], ts[i:i + 1024], use_reentrant=False) for i in range(0, len(ts), 1024))
        return tot if reduction == "sum" else tot / len(ts)

    def val_loss():
        model.eval(); tot = n = 0
        with torch.no_grad():
            for ids in batches(val, bs, random.Random(0)):
                inp, att, lab = collate(val, ids, pad, "cuda")
                l = lm_loss(inp, att, lab, "sum")
                tot += l.item(); n += int((lab[:, 1:] != -100).sum())
        model.train(); return tot / n

    best, step, t0 = 1e9, step0, time.time()
    with mlflow.start_run(run_name=out_name):
        mlflow.log_params({"epochs": epochs, "lr": lr, "lora_r": r, "n_train": len(train), "n_val": len(val), "max_svg_tokens": max_svg_tokens})
        v0 = val_loss(); mlflow.log_metric("val_loss", v0, step=step)
        if resume_adapter:
            best = v0  # adapter/ already holds the best weights seen before the stop; only overwrite on improvement
        model.train()
        for ep in range(start_epoch, epochs):
            bl = batches(train, bs, random.Random(ep)); acc = 0
            for k, ids in enumerate(bl):
                inp, att, lab = collate(train, ids, pad, "cuda")
                loss = lm_loss(inp, att, lab, "mean")
                (loss / accum).backward(); acc += 1
                if acc == accum or k == len(bl) - 1:
                    torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(); acc = 0; step += 1
                    if step % 5 == 0:
                        mlflow.log_metric("train_loss", loss.item(), step=step)
                        print(f"ep{ep} step {step}/{total} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
                    if step >= total:
                        break
            vl = val_loss(); mlflow.log_metric("val_loss", vl, step=step); print(f"epoch {ep} val_loss {vl:.4f}", flush=True)
            if keep_epochs:
                model.save_pretrained(out_dir / f"adapter_ep{ep + 1}")  # per-epoch snapshot (evaluate any epoch later)
                torch.save(opt.state_dict(), out_dir / f"opt_ep{ep + 1}.pt")  # exact resume: optimizer moments (resume from adapter_epN + opt_epN.pt)
                if (out_dir / f"opt_ep{ep}.pt").exists(): (out_dir / f"opt_ep{ep}.pt").unlink()  # keep only the latest
            if vl < best:
                best = vl; model.save_pretrained(out_dir / "adapter")
            if step >= total:
                break
        mlflow.log_metric("best_val_loss", best)
    # merge best adapter into base weights -> full model dir
    del model, opt; torch.cuda.empty_cache()
    from peft import PeftModel

    base = AutoModelForImageTextToText.from_pretrained(init_model or name, dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, out_dir / "adapter").merge_and_unload()
    merged.save_pretrained(out_dir / "merged"); proc.save_pretrained(out_dir / "merged")
    for f in ["chat_template.jinja", "generation_config.json"]:
        src = Path(__import__("huggingface_hub").snapshot_download(name)) / f
        if src.exists():
            shutil.copy(src, out_dir / "merged" / f)
    print("merged ->", out_dir / "merged")
    return out_dir / "merged"
