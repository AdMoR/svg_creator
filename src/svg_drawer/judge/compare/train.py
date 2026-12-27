"""Fine-tune judges on the hierarchical-rubric train split (continuing from judge_v8's adapter).
modes: item_base   per-item judge (image, statement) -> yes/no, negatives = foreign + chaos only        (control, no variations)
       item_var    same + Qwen4 variation negatives, BCE only
       item_con    same + pairwise contrastive loss  softplus(-(s_ref - s_var))  on (reference, variation) of the same statement   [idea 2]
       list_img    list judge, image + rubric, all items in one pass  (trained on variation data)
       list_code   list judge, image + SVG code + rubric                                                       [idea 1]
"""
from __future__ import annotations

import random, sys
from pathlib import Path

import numpy as np, pandas as pd

from .common import CMP, ROOT


def load_train():
    import os; sp = os.environ.get("TRAIN_SPLIT", "train"); I = pd.read_parquet(CMP / f"images_{sp}.parquet"); L = pd.read_parquet(CMP / f"labels_{sp}.parquet")
    return I, L


def run(mode: str, epochs=3, lr=5e-5, bs=8, accum=2, lam=1.0, replay=0.25, seed=0, name=None):
    import mlflow, torch
    from peft import PeftModel
    from svg_drawer.judge.pointwise.infer import Judge
    from .listjudge import ListJudge

    name = name or f"judge_{mode}"; out = ROOT / "data/checkpoints" / f"cmp_{name}"
    I, L = load_train(); rng = random.Random(seed)
    use_var = mode != "item_base"; is_list = mode.startswith("list")
    L = L[L.label >= 0]
    if mode == "item_base": L = L[L.kind != "var"]
    img = I.set_index("image_id")
    mlflow.set_tracking_uri("http://127.0.0.1:5000"); mlflow.set_experiment("judge_cmp/training" + ("_smoke" if __import__("os").environ.get("TRAIN_SPLIT") else ""))
    with mlflow.start_run(run_name=name):
        mlflow.log_params({"mode": mode, "epochs": epochs, "lr": lr, "lam": lam if mode == "item_con" else 0, "n_images": L.image_id.nunique(), "n_rows": len(L), "init": "judge_v8", "replay": replay})
        step = 0
        if is_list:
            J = ListJudge(adapter=str(ROOT / "data/checkpoints/judge_v8"), with_code=(mode == "list_code"), trainable=True)
            model = J.model; model.gradient_checkpointing_enable(); model.enable_input_require_grads()
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
            LF = pd.read_parquet(CMP / f"labels_{__import__('os').environ.get('TRAIN_SPLIT', 'train')}.parquet"); LF = LF[LF.image_id.isin(L.image_id)]
            if mode == "list_img" or mode == "list_code": pass
            groups = [g.sort_values("item_idx") for _, g in LF.groupby("image_id")]
            for ep in range(epochs):
                model.train(); rng.shuffle(groups); tot = []
                for k, g in enumerate(groups):
                    im = img.loc[g.image_id.iloc[0]]; full = g
                    s = J.logit_diffs(open(im.png, "rb").read(), list(full.statement), list(full.level), im.svg, grad=True)
                    m = torch.tensor((full.label >= 0).values, device="cuda"); y = torch.tensor((full.label == 1).values, dtype=torch.float32, device="cuda")
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(s[m], y[m]) / accum
                    loss.backward(); tot.append(loss.item() * accum)
                    if (k + 1) % accum == 0:
                        opt.step(); opt.zero_grad(); step += 1
                        if step % 10 == 0: mlflow.log_metric("train_loss", float(np.mean(tot[-20:])), step=step)
                mlflow.log_metric("epoch_loss", float(np.mean(tot)), step=ep)
        else:
            J = Judge(adapter=None, batch_size=bs)
            model = PeftModel.from_pretrained(J.model, str(ROOT / "data/checkpoints/judge_v8"), is_trainable=True)
            model.gradient_checkpointing_enable(); model.enable_input_require_grads(); J.model = model
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
            rows = [dict(png=img.loc[r.image_id].png, st=r.statement, y=int(r.label), pair=-1) for r in L.itertuples()]
            pairs = []
            if mode == "item_con":
                ref = L[L.kind == "ref"].set_index(["seed_id", "item_idx"])
                for r in L[(L.kind == "var") & (L.label == 0)].itertuples():
                    key = (r.seed_id, r.item_idx)
                    if key in ref.index: pairs.append((ref.loc[key].image_id, r.image_id, r.statement))
            # replay of judge_v8 training pairs so the general skills are kept
            P8 = pd.read_parquet(ROOT / "data/p3/v8/pairs_balanced.parquet"); P8 = P8[P8.split == "train"].sample(int(replay * len(rows)), random_state=seed)
            replay_rows = [dict(png=r.image_path, st=r.statement, y=int(r.label), pair=-1) for r in P8.itertuples()]
            mlflow.log_params({"n_pairs": len(pairs), "n_replay": len(replay_rows)})
            for ep in range(epochs):
                model.train(); allr = rows + replay_rows; rng.shuffle(allr); prs = pairs[:]; rng.shuffle(prs)
                nb = len(allr) // bs; tot = []
                for b in range(nb):
                    batch = allr[b * bs:(b + 1) * bs]; npr = 0
                    if pairs:  # 4 contrastive pairs per step -> 8 extra rows
                        sel = [prs[(b * 4 + j) % len(prs)] for j in range(4)]; npr = 4
                        for a, v, st in sel: batch += [dict(png=img.loc[a].png, st=st, y=1, pair=1), dict(png=img.loc[v].png, st=st, y=0, pair=1)]
                    inp = J.build_inputs([open(r["png"], "rb").read() for r in batch], [r["st"] for r in batch]).to("cuda")
                    lg = model(**inp, logits_to_keep=1).logits[:, -1, :].float()
                    s = torch.logsumexp(lg[:, J.yes], -1) - torch.logsumexp(lg[:, J.no], -1)
                    y = torch.tensor([r["y"] for r in batch], dtype=torch.float32, device="cuda")
                    bce = torch.nn.functional.binary_cross_entropy_with_logits(s, y); loss = bce
                    if npr:
                        sp = s[bs:].view(npr, 2); con = torch.nn.functional.softplus(-(sp[:, 0] - sp[:, 1])).mean(); loss = bce + lam * con
                    (loss / accum).backward(); tot.append(loss.item())
                    if (b + 1) % accum == 0:
                        opt.step(); opt.zero_grad(); step += 1
                        if step % 10 == 0: mlflow.log_metric("train_loss", float(np.mean(tot[-20:])), step=step)
                mlflow.log_metric("epoch_loss", float(np.mean(tot)), step=ep)
        model.save_pretrained(out); print("saved", out)
        mlflow.log_param("adapter", str(out))


if __name__ == "__main__":
    run(sys.argv[1], epochs=int(sys.argv[2]) if len(sys.argv) > 2 else 3)
