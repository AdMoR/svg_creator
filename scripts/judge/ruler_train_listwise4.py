"""v4 = v3 + a third kind of negative (level -5, ruler_hardneg.py): a small policy's drawing for the same description that the v3_10k judge
scores high and the 27B scores low. Target .02; ordered only below the primitive and the real parts (no order imposed against the other negatives,
not part of ListMLE), with its own calibration term (weight .5). Ladder metrics leave it out, so they compare with v3; "hard" / "p_hard" report it.

List-wise training v3 of the 0.8B judge on the series of ruler_series3.py (concept readability only): same loss as v2, plus wrong-subject negatives (levels -4, -3) that teach it to read the description.
Loss = ListMLE on the strict level order + calibration (BCE of P(yes) against a fixed target per level) + range hinge (each series must span >= 0.8 of the score range).
Level targets: -4 (wrong subject, complete) -> .01, -3 (wrong subject, parts removed) -> .02, -2 -> .02, -1 -> .05 (noise), 0 (primitive form) -> .10, +k -> .10 + .87 k / P (finished drawing = .97).
Splits: val = --n-val series held out of the train split; test = test-split series. 3 epochs, a checkpoint after each, evaluated on val and test; best val loss kept.
Everything (params, splits, curves, per-checkpoint metrics, example sheets, tables, adapters) is logged to MLflow.
usage: ruler_train_listwise2.py [--epochs 3] [--n-val 100] [--min-pos 3] [--out DIR] [--limit N] [--eval-every 200]"""
import sys, json, argparse, random, time, shutil
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]
from ruler_train_pairjudge import Judge
D = ROOT / "data/ruler/series3"; HD = ROOT / "data/ruler/hardneg"
MLFLOW_DB = f"sqlite:///{ROOT}/data/judge_cmp/mlflow.db"; EXPERIMENT = "svg_drawer/judge_listwise_v2"

def target(lv, top):
    return {-4: .01, -3: .02, -2: .02, -1: .05, 0: .10}.get(lv, .10 + .87 * lv / top if lv > 0 else .02)

def load(min_pos):
    R = {r["id"]: r for f in (ROOT / "data/ruler/full/drawings.jsonl", ROOT / "data/ruler/series/extra.jsonl", ROOT / "data/ruler/series/extra10k.jsonl", ROOT / "data/ruler/series/extra_rest.jsonl", ROOT / "data/ruler/csvg/drawings.jsonl") if f.exists() for r in map(json.loads, open(f))}
    HARD = {h["pid"]: h for h in map(json.loads, open(HD / "hardneg.jsonl")) if h.get("path")}
    S = []
    for s in map(json.loads, open(D / "series.jsonl")):
        if "levels" not in s or s["n_pos"] < min_pos: continue
        lv = [l["level"] for l in s["levels"]]; top = max(lv)
        e = {**s, "r": R[s["pid"]], "lv": lv, "t": torch.tensor([target(l, top) for l in lv]), "paths": [D / "png" / l["path"] for l in s["levels"]]}
        h = HARD.get(s["pid"])
        if h: e.update(lv=[-5] + lv, t=torch.cat([torch.tensor([.02]), e["t"]]), paths=[HD / h["path"]] + e["paths"], levels=[{"level": -5, "changed": 0.0}] + s["levels"])
        S.append(e)
    return [s for s in S if s["split"] == "train"], [s for s in S if s["split"] == "test"]

def scores(J, s): return torch.stack([J.z(p, s["r"], 1) for p in s["paths"]])   # ascending level

def loss_parts(s, z):
    h = int(s["lv"][0] == -5); t = s["t"].to(z.device); o = z[h:].flip(0)
    L = sum(torch.logsumexp(o[i:], 0) - o[i] for i in range(len(o) - 1)) / (len(o) - 1)   # strict order: highest level first
    cal = F.binary_cross_entropy_with_logits(z[h:], t[h:]) - F.binary_cross_entropy(t[h:], t[h:])   # 0 when P(yes) == target
    if h:
        L = L + F.softplus(z[0] - z[1:][[i for i, l in enumerate(s["lv"][1:]) if l >= 0]]).mean()
        cal = cal + .5 * (F.binary_cross_entropy_with_logits(z[0], t[0]) - F.binary_cross_entropy(t[0], t[0]))
    p = torch.sigmoid(z); rng = F.relu(.8 - (p.max() - p.min())) ** 2
    return L, cal, rng

def loss_fn(s, z, w=(1., 1., 2.)):
    L, cal, rng = loss_parts(s, z); return w[0] * L + w[1] * cal + w[2] * rng

def metrics(S, Z):
    """Pair ordering accuracy by kind of pair + score-range statistics (P(yes) = sigmoid(z))."""
    acc = {k: [] for k in ("all", "detail", "noise", "across", "wrong", "unseen_noise", "full")}; rho = []; mae = []; span = []; byl = {"noise": [], "wrong": [], "primitive": [], "top": []}
    hard, p_hard = [], []
    for s, z in zip(S, Z):
        lv = s["lv"]; good = []; t = s["t"].numpy()
        if lv[0] == -5:
            hard += [float(z[j] > z[0]) for j in range(1, len(lv)) if lv[j] >= 0]; p_hard.append(1 / (1 + np.exp(-z[0]))); lv, z, t = lv[1:], z[1:], t[1:]
        p = 1 / (1 + np.exp(-np.asarray(z)))
        for i in range(len(lv)):
            for j in range(i + 1, len(lv)):
                ok = float(z[j] > z[i]) + .5 * float(z[j] == z[i]); good.append(ok); acc["all"].append(ok)
                k = "wrong" if lv[i] <= -3 else "detail" if lv[i] >= 0 else "noise" if lv[j] <= 0 else "across"; acc[k].append(ok)
                if s["source"] == "blob" and -2 <= lv[i] < 0 and lv[j] <= 0: acc["unseen_noise"].append(ok)
        acc["full"].append(float(np.mean(good) == 1)); rho.append(float(np.corrcoef(np.argsort(np.argsort(z)), np.arange(len(z)))[0, 1]))
        mae.append(float(np.abs(p - t).mean())); span.append(float(p.max() - p.min()))
        byl["noise"] += list(p[[i for i, l in enumerate(lv) if -2 <= l < 0]]); byl["wrong"] += list(p[[i for i, l in enumerate(lv) if l <= -3]]); byl["primitive"].append(p[lv.index(0)]); byl["top"].append(p[-1])
    m = {k: round(float(np.mean(v)), 3) if v else None for k, v in acc.items()}
    return {**m, "spearman": round(float(np.mean(rho)), 3), "cal_mae": round(float(np.mean(mae)), 3), "range_mean": round(float(np.mean(span)), 3), "range_ge_0.8": round(float(np.mean([x >= .8 for x in span])), 3),
            "p_noise": round(float(np.mean(byl["noise"])), 3), "p_wrong": round(float(np.mean(byl["wrong"])), 3), "p_primitive": round(float(np.mean(byl["primitive"])), 3), "p_top": round(float(np.mean(byl["top"])), 3), "series": len(S), "hard": round(float(np.mean(hard)), 3) if hard else None, "p_hard": round(float(np.mean(p_hard)), 3) if p_hard else None}

def evaluate(J, S):
    J.model.eval(); Z = []; L = []
    with torch.no_grad():
        for s in S:
            z = scores(J, s); Z.append(z.cpu().numpy()); L.append(float(loss_fn(s, z)))
    J.model.train(); return {"loss": round(float(np.mean(L)), 4), **metrics(S, Z)}, Z

# ---- MLflow ------------------------------------------------------------------------------------------------------------------------------
def mlflow_start(a, params):
    import os, mlflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", MLFLOW_DB))
    if not mlflow.get_experiment_by_name(EXPERIMENT): mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "data/mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT); mlflow.start_run(run_name=a.name); mlflow.log_params(params); return mlflow

def mlflow_metrics(ml, prefix, m, step): ml.log_metrics({f"{prefix}/{k}": v for k, v in m.items() if isinstance(v, (int, float)) and v == v}, step=step)

def log_examples(ml, tag, ex, Z):
    """One sheet per example series (images + P(yes) against target) and a calibration / distribution figure, under eval_examples/<tag>/."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from PIL import Image
    for s, z in zip(*ex_zip(ex, Z)):
        p = 1 / (1 + np.exp(-np.asarray(z))); n = len(s["lv"]); fig, ax = plt.subplots(2, n, figsize=(1.9 * n, 3.4), gridspec_kw={"height_ratios": [4, 1]})
        ax = np.atleast_2d(ax).reshape(2, n)
        for i in range(n):
            im = Image.open(s["paths"][i]).convert("RGB"); im.thumbnail((300, 300)); ax[0, i].imshow(im); ax[0, i].axis("off"); l = s["lv"][i]
            ax[0, i].set_title(("hard negative" if l == -5 else "L%+d wrong subject" % l if l <= -3 else "L%+d noise" % l if l < 0 else f"L{l:+d}") if l else "L0 primitive", fontsize=8); ax[1, i].bar([0], [p[i]], color="#2a6fdb", width=.5); ax[1, i].plot([-.4, .4], [float(s["t"][i])] * 2, color="#d9822b", lw=2)
            ax[1, i].set_ylim(0, 1); ax[1, i].set_xlim(-.5, .5); ax[1, i].set_xticks([]); ax[1, i].set_yticks([0, .5, 1] if i == 0 else []); ax[1, i].set_xlabel(f"P={p[i]:.2f}", fontsize=8)
        fig.suptitle(f"{s['split']} {s['pid'][:8]} · noise from {s['source']} · blue = P(yes), orange = target", fontsize=9); fig.tight_layout(); ml.log_figure(fig, f"eval_examples/{tag}/{s['split']}_{s['pid'][:8]}.png"); plt.close(fig)

def ex_zip(ex, Z): return ex, Z

def log_dist(ml, tag, S, Z):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    p = np.concatenate([1 / (1 + np.exp(-np.asarray(z))) for z in Z]); t = np.concatenate([s["t"].numpy() for s in S])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4)); ax[0].scatter(t + np.random.default_rng(0).normal(0, .008, len(t)), p, s=6, alpha=.4); ax[0].plot([0, 1], [0, 1], color="#d9822b"); ax[0].set_xlabel("target P(yes) of the level"); ax[0].set_ylabel("P(yes)"); ax[0].set_title("calibration, test images")
    ax[1].hist(p, bins=20, range=(0, 1), color="#2a6fdb"); ax[1].set_xlabel("P(yes)"); ax[1].set_title("distribution of scores"); fig.tight_layout(); ml.log_figure(fig, f"eval_examples/{tag}/calibration_distribution.png"); plt.close(fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--n-val", type=int, default=100); ap.add_argument("--min-pos", type=int, default=3); ap.add_argument("--eval-every", type=int, default=200); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--ckpt-every", type=int, default=0)
    ap.add_argument("--name", default="v4_hardneg"); ap.add_argument("--out", default=str(ROOT / "data/ruler/pairjudge/listwise_v4")); a = ap.parse_args()
    random.seed(0); torch.manual_seed(0); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tr, te = load(a.min_pos); random.shuffle(tr); va, tr = tr[: a.n_val], tr[a.n_val:]
    if a.limit: tr, te, va = tr[: a.limit], te[: a.limit], va[: a.limit]
    nimg = lambda S: sum(len(s["paths"]) for s in S); print(f"series: train {len(tr)} val {len(va)} test {len(te)}; train images {nimg(tr)}", flush=True)
    rs = random.Random(1); ex_te = rs.sample(range(len(te)), min(12, len(te))); ex_va = rs.sample(range(len(va)), min(4, len(va)))
    log = {"args": vars(a), "train": [], "val": [], "ckpt": {}, "test": {}}
    ml = mlflow_start(a, {**vars(a), "model": "Qwen/Qwen3.5-0.8B", "lora_rank": 32, "image_size": 1000, "n_train_series": len(tr), "n_val_series": len(va), "n_test_series": len(te), "n_train_images": nimg(tr),
                          "criterion": "concept readability", "loss": "ListMLE + BCE calibration (targets per level) + range hinge", "noise": "80% other drawings, 20% synthetic, blob test-only", "level0": "fitted ellipse, tinted when sparse", "wrong_subject": "27B-chosen other drawing at -4 (complete) and -3 (half built)"})
    ml.log_dict({"train": [s["pid"] for s in tr], "val": [s["pid"] for s in va], "test": [s["pid"] for s in te]}, "split.json")
    ml.log_dict({"length_hist_train": {str(n): sum(len(s["lv"]) == n for s in tr) for n in range(5, 14)}, "source_train": {k: sum(s["source"] == k for s in tr) for k in {s["source"] for s in tr}}, "source_test": {k: sum(s["source"] == k for s in te) for k in {s["source"] for s in te}}}, "dataset_stats.json")
    def save(): json.dump(log, open(out / "log.json", "w"), indent=1)
    def checkpoint(tag, step, J):
        """Evaluate on val and test, log metrics, example sheets, tables."""
        v, Zv = evaluate(J, va); m, Zt = evaluate(J, te); log["ckpt"][tag] = {"step": step, "val": v, "test": m}; save()
        print(f"CKPT {tag} step {step} val {json.dumps(v)}\nCKPT {tag} test {json.dumps(m)}", flush=True); mlflow_metrics(ml, "ckpt_val", v, step); mlflow_metrics(ml, "ckpt_test", m, step)
        log_examples(ml, tag, [te[i] for i in ex_te], [Zt[i] for i in ex_te]); log_examples(ml, tag, [va[i] for i in ex_va], [Zv[i] for i in ex_va]); log_dist(ml, tag, te, Zt)
        ml.log_dict({"test": [{"pid": s["pid"], "source": s["source"], "levels": s["lv"], "target": [round(float(x), 3) for x in s["t"]], "p_yes": [round(float(1 / (1 + np.exp(-x))), 3) for x in z]} for s, z in zip(te, Zt)]}, f"eval_tables/test_{tag}.json")
        return v
    # baselines: ink amount only
    log["test"]["ink_only"] = metrics(te, [np.array([l["changed"] for l in s["levels"]]) for s in te]); mlflow_metrics(ml, "test_ink_only", log["test"]["ink_only"], 0)
    J = Judge("Qwen/Qwen3.5-0.8B", 32, 1000, "cuda"); v = checkpoint("epoch0_untrained", 0, J); mlflow_metrics(ml, "val", v, 0)
    opt = torch.optim.AdamW([p for p in J.model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01); best = (v["loss"], "epoch0_untrained"); step = 0; run = []; t0 = time.time()
    for ep in range(1, a.epochs + 1):
        random.shuffle(tr); J.model.train()
        for i, s in enumerate(tr):
            z = scores(J, s); parts = loss_parts(s, z); L = parts[0] + parts[1] + 2 * parts[2]; (L / a.accum).backward(); run.append([float(L.detach())] + [float(x.detach()) for x in parts])
            if (i + 1) % a.accum and i + 1 < len(tr): continue
            torch.nn.utils.clip_grad_norm_([q for q in J.model.parameters() if q.requires_grad], 1.0); opt.step(); opt.zero_grad(); step += 1
            if step % 10 == 0:
                m = np.mean(run, 0); run = []; log["train"].append({"step": step, "loss": round(float(m[0]), 4)}); print(f"epoch {ep} step {step} loss {m[0]:.3f} (list {m[1]:.3f} cal {m[2]:.3f} range {m[3]:.3f}) {time.time() - t0:.0f}s", flush=True)
                ml.log_metrics({"train/loss": float(m[0]), "train/listmle": float(m[1]), "train/calibration": float(m[2]), "train/range": float(m[3])}, step=step)
            if step % a.eval_every == 0 and i + 1 < len(tr):
                v, _ = evaluate(J, va); log["val"].append({"step": step, "epoch": ep, **v}); save(); print(f"VAL step {step}", json.dumps(v), flush=True); mlflow_metrics(ml, "val", v, step)
            if a.ckpt_every and step % a.ckpt_every == 0 and i + 1 < len(tr):
                tag = f"step{step}"; v = checkpoint(tag, step, J); log["val"].append({"step": step, "epoch": ep, **v}); mlflow_metrics(ml, "val", v, step)
                J.model.save_pretrained(out / tag); ml.log_artifacts(str(out / tag), f"checkpoints/{tag}")
                if v["loss"] < best[0]: best = (v["loss"], tag)
        tag = f"epoch{ep}"; v = checkpoint(tag, step, J); log["val"].append({"step": step, "epoch": ep, **v}); mlflow_metrics(ml, "val", v, step)
        J.model.save_pretrained(out / tag); ml.log_artifacts(str(out / tag), f"checkpoints/{tag}")
        if v["loss"] < best[0]: best = (v["loss"], tag)
        print(f"epoch {ep} done, best so far {best[1]}", flush=True)
    shutil.copytree(out / best[1], out / "adapter", dirs_exist_ok=True) if best[1] != "epoch0_untrained" else None
    log["best"] = best[1]; log["train_seconds"] = round(time.time() - t0); save(); ml.set_tag("best_checkpoint", best[1]); ml.log_artifact(str(out / "log.json")); ml.end_run()
    print("CKPT best", best[1], "\nsaved", out, flush=True)
