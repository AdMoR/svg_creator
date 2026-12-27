"""List-wise (Plackett-Luce / ListMLE) training of the 0.8B judge on the ordered series of ruler_series.py, concept readability only.
Validation = 50 series held out of the train split, scored during training (early stopping, best adapter kept). Test = the test-split series.
usage: ruler_train_listwise.py [--epochs 4] [--out DIR] [--n-val 50] [--eval-every 100]"""
import sys, json, argparse, random, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]
from ruler_train_pairjudge import Judge
D = ROOT / "data/ruler/series"
MLFLOW_DB = f"sqlite:///{ROOT}/data/judge_cmp/mlflow.db"; EXPERIMENT = "svg_drawer/judge_listwise"

def mlflow_start(a, params):
    import os, mlflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", MLFLOW_DB))
    if not mlflow.get_experiment_by_name(EXPERIMENT): mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "data/mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT); mlflow.start_run(run_name=Path(a.out).name); mlflow.log_params(params); return mlflow

def mlflow_metrics(ml, prefix, m, step): ml.log_metrics({f"{prefix}/{k}": v for k, v in m.items() if isinstance(v, (int, float)) and v == v}, step=step)

def load():
    R = {r["id"]: r for f in (ROOT / "data/ruler/full/drawings.jsonl", D / "extra.jsonl") if f.exists() for r in map(json.loads, open(f))}
    G = {x["pid"]: x["p"] for x in map(json.loads, open(D / "grade.jsonl"))} if (D / "grade.jsonl").exists() else {}
    S = []
    for s in map(json.loads, open(D / "series.jsonl")):
        if "levels" in s: S.append({**s, "r": R[s["pid"]], "teacher": G.get(s["pid"]), "paths": [D / "png" / s["pid"] / f"L{l['level']}.png" for l in s["levels"]]})
    return [s for s in S if s["split"] == "train"], [s for s in S if s["split"] == "test"]

def scores(J, s): return torch.stack([J.z(p, s["r"], 1) for p in s["paths"]])   # ascending level

def order(s, z):
    """Indices from best to worst. Adjacent detail levels where the teacher sees a clear drop (> 0.2) are treated as tied: ordered by the model's own score."""
    lv = [l["level"] for l in s["levels"]]; t = s["teacher"]; groups = []
    for i in range(len(lv)):
        if t and groups and lv[i] > 0 and None not in (t[i], t[i - 1]) and t[i] < t[i - 1] - .2: groups[-1].append(i)
        else: groups.append([i])
    return [i for g in reversed(groups) for i in sorted(g, key=lambda k: -float(z[k]))]

def loss_fn(s, z):
    o = z[order(s, z.detach())]; L = sum(torch.logsumexp(o[i:], 0) - o[i] for i in range(len(o) - 1)) / (len(o) - 1)
    top = z[-1]; bottom = z[0]   # light calibration with softened targets: finished drawing -> yes (when the teacher agrees), noisiest -> no
    if not s["teacher"] or (s["teacher"][-1] or 0) > .5: L = L + .5 * F.binary_cross_entropy_with_logits(top, top.new_tensor(.9))
    return L + .5 * F.binary_cross_entropy_with_logits(bottom, bottom.new_tensor(.1))

def metrics(S, Z):
    """Share of correctly ordered image pairs (by constructed level), overall and by kind of pair."""
    acc = {k: [] for k in ("all", "detail", "noise", "across", "unseen_noise", "full")}; rho = []
    for s, z in zip(S, Z):
        lv = [l["level"] for l in s["levels"]]; good = []
        for i in range(len(lv)):
            for j in range(i + 1, len(lv)):
                ok = float(z[j] > z[i]) + .5 * float(z[j] == z[i]); good.append(ok); acc["all"].append(ok)
                k = "detail" if lv[i] >= 0 else "noise" if lv[j] <= 0 else "across"; acc[k].append(ok)
                if s["source"] == "blob" and lv[i] < 0 and lv[j] <= 0: acc["unseen_noise"].append(ok)
        acc["full"].append(float(np.mean(good) == 1))
        r = np.argsort(np.argsort(z)); rho.append(float(np.corrcoef(r, np.arange(len(z)))[0, 1]))
    return {**{k: round(float(np.mean(v)), 3) if v else None for k, v in acc.items()}, "spearman": round(float(np.mean(rho)), 3), "series": len(S)}

def evaluate(J, S):
    J.model.eval(); Z = []; L = []
    with torch.no_grad():
        for s in S:
            z = scores(J, s); Z.append(z.cpu().numpy()); L.append(float(loss_fn(s, z)))
    J.model.train(); return {"loss": round(float(np.mean(L)), 4), **metrics(S, Z)}, Z

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--n-val", type=int, default=50); ap.add_argument("--eval-every", type=int, default=100); ap.add_argument("--patience", type=int, default=6); ap.add_argument("--out", default=str(ROOT / "data/ruler/pairjudge/listwise")); a = ap.parse_args()
    random.seed(0); torch.manual_seed(0); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tr, te = load(); random.shuffle(tr); va, tr = tr[: a.n_val], tr[a.n_val:]; print(f"series: train {len(tr)} val {len(va)} test {len(te)}; train images {sum(len(s['paths']) for s in tr)}", flush=True)
    log = {"args": vars(a), "train": [], "val": [], "test": {}}
    ml = mlflow_start(a, {**vars(a), "model": "Qwen/Qwen3.5-0.8B", "lora_rank": 32, "image_size": 1000, "n_train_series": len(tr), "n_val_series": len(va), "n_test_series": len(te),
                          "n_train_images": sum(len(s["paths"]) for s in tr), "criterion": "concept readability"})
    ml.log_dict({"train": [s["pid"] for s in tr], "val": [s["pid"] for s in va], "test": [s["pid"] for s in te]}, "split.json")
    def save(): json.dump(log, open(out / "log.json", "w"), indent=1)
    # baselines that need no training: ink amount (changed pixels away from the core) and the 27B teacher
    log["test"]["ink_only"] = metrics(te, [np.array([l["changed"] for l in s["levels"]]) for s in te])
    T = [s for s in te if s["teacher"] and None not in s["teacher"]]
    if T: log["test"]["qwen27"] = metrics(T, [np.array(s["teacher"]) for s in T])
    J = Judge("Qwen/Qwen3.5-0.8B", 32, 1000, "cuda")
    log["test"]["untrained"] = evaluate(J, te)[0]; v, _ = evaluate(J, va); log["val"].append({"step": 0, **v}); save()
    for k, m in log["test"].items(): print("TEST", k, json.dumps(m), flush=True)
    print("VAL step 0", json.dumps(v), flush=True); mlflow_metrics(ml, "val", v, 0)
    for k, m in log["test"].items(): mlflow_metrics(ml, f"test_{k}", m, 0)
    opt = torch.optim.AdamW([p for p in J.model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01); best = v["loss"]; bad = step = 0; run = []; t0 = time.time(); stop = False
    for ep in range(1, a.epochs + 1):
        random.shuffle(tr); J.model.train()
        for i, s in enumerate(tr):
            L = loss_fn(s, scores(J, s)); (L / a.accum).backward(); run.append(float(L.detach()))
            if (i + 1) % a.accum and i + 1 < len(tr): continue
            torch.nn.utils.clip_grad_norm_([q for q in J.model.parameters() if q.requires_grad], 1.0); opt.step(); opt.zero_grad(); step += 1
            if step % 10 == 0:
                m = float(np.mean(run)); run = []; log["train"].append({"step": step, "loss": round(m, 4)}); print(f"epoch {ep} step {step} loss {m:.3f} {time.time() - t0:.0f}s", flush=True); ml.log_metric("train/loss", m, step=step)
            if step % a.eval_every == 0 or i + 1 == len(tr):
                v, _ = evaluate(J, va); log["val"].append({"step": step, "epoch": ep, **v}); save(); print(f"VAL step {step}", json.dumps(v), flush=True); mlflow_metrics(ml, "val", v, step)
                if v["loss"] < best - .002: best = v["loss"]; bad = 0; J.model.save_pretrained(out / "adapter")
                else: bad += 1
                if bad >= a.patience: stop = True; break
        if stop: print("early stop", flush=True); break
    if not (out / "adapter").exists(): J.model.save_pretrained(out / "adapter")
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(J.model, load_file(str(out / "adapter/adapter_model.safetensors")))   # best validation adapter
    m, Z = evaluate(J, te); log["test"]["trained"] = m; log["train_seconds"] = round(time.time() - t0); save()
    json.dump([{"pid": s["pid"], "levels": [l["level"] for l in s["levels"]], "z": [round(float(x), 3) for x in z]} for s, z in zip(te, Z)], open(out / "test_scores.json", "w"))
    mlflow_metrics(ml, "test_trained", m, step); ml.log_artifact(str(out / "log.json")); ml.log_artifact(str(out / "test_scores.json")); ml.log_artifacts(str(out / "adapter"), "adapter"); ml.end_run()
    print("TEST trained", json.dumps(m), "\nsaved", out, flush=True)
