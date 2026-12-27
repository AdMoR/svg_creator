"""Judge training v5 (grid-search version). Differences from listwise4:
 - targets: primitive .10, real parts linear .10 -> --top (finished drawing, default .9); every negative kind (-5 hard, -4, -3 wrong subject, -2/-1 noise) only has a CAP (--cap): no pull below it;
   positives have a tolerance band (--tol): calibration pulls P(yes) only when it leaves the band (gradient of BCE against clamp(p, t-tol, t+tol)).
 - margin term (--margin m, --w-margin): the finished positive must exceed the finished wrong-subject drawing (-4) and the hard negative (-5) by m in P(yes) (squared hinge).
 - cosine schedule with warm-up, EMA of the LoRA weights (evaluated and saved), LoRA dropout, image size, rank, accumulation: all arguments.
 - model selection score S (mean of 6 terms in [0,1]) from val series + half of the "policy drawings" gate (480 drawings with Qwen 27B scores in data/ruler/rl08/eval/before); test + other gate half only at the last epoch.
usage: ruler_train_listwise5.py --name N [--out-root data/ruler/grid] [--n-train 500] [--epochs 2] [--lr 5e-5] [--rank 32] ..."""
import argparse, io, json, random, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]
import ruler_train_listwise4 as T4
from ruler_train_pairjudge import Judge
EXPERIMENT = "svg_drawer/judge_grid_v5"


def levels_target(s, top, cap, size_prim=.10):
    P = max(s["lv"]); return torch.tensor([cap * .5 if l < 0 else size_prim + (top - size_prim) * l / P for l in s["lv"]])


def tgt_eff(p, s, a):
    """Target the calibration term pulls towards: inside the tolerance band / below the cap the target equals p (no gradient)."""
    P = max(s["lv"]); out = []
    for pi, l in zip(p.detach(), s["lv"]):
        if l < 0: out.append(torch.clamp(pi, max=a.cap))
        else:
            t = a.prim + (a.top - a.prim) * l / P; out.append(torch.clamp(pi, t - a.tol, t + a.tol))
    return torch.stack(out)


def ent(t): return F.binary_cross_entropy(t, t)


def terms(s, z, a):
    lv = s["lv"]; p = torch.sigmoid(z); h = lv[0] == -5; base = list(range(1 if h else 0, len(lv)))
    o = z[base].flip(0); lm = sum(torch.logsumexp(o[i:], 0) - o[i] for i in range(len(o) - 1)) / (len(o) - 1)
    if h: lm = lm + a.w_hard * F.softplus(z[0] - z[[i for i, l in enumerate(lv) if l >= 0]]).mean()
    te = tgt_eff(p, s, a).to(z.device); ce = F.binary_cross_entropy_with_logits(z, te, reduction="none") - torch.stack([ent(t) for t in te])
    cal = ce[base].mean() + (a.w_hard * .5 * ce[0] if h else 0.)
    top = p[-1]; ng = [i for i, l in enumerate(lv) if l in (-4, -5)]
    mg = (F.relu(a.margin - (top - p[ng])) ** 2).mean() if ng else z.new_zeros(())
    rng = F.relu(a.range_min - (p.max() - p.min())) ** 2
    return {"list": lm, "cal": cal, "margin": mg, "range": rng}, lm + cal + a.w_margin * mg + a.w_range * rng


def scores(J, s): return torch.stack([J.z(p, s["r"], 1) for p in s["paths"]])


def series_metrics(S, Z, a):
    for s in S: s["t"] = levels_target(s, a.top, a.cap)
    m = T4.metrics(S, Z); ok = []; r7 = []; tp = []
    for s, z in zip(S, Z):
        p = 1 / (1 + np.exp(-np.asarray(z))); lv = s["lv"]; ng = [i for i, l in enumerate(lv) if l in (-4, -5)]; tp.append(p[-1]); r7.append(float(p.max() - p.min() >= .7))
        if ng: ok.append(float(p[-1] - p[ng].max() >= .5))
    m.update({"margin_ok": round(float(np.mean(ok)), 3), "range_ge_0.7": round(float(np.mean(r7)), 3), "p_top": round(float(np.mean(tp)), 3)}); return m


class Gate:
    """480 policy drawings of the GRPO test (120 prompts x 4) with Qwen 27B scores; selection half / report half split by prompt."""
    def __init__(self):
        D = ROOT / "data/ruler/rl08/eval/before"; R = [json.loads(l) for l in (D / "rows.jsonl").open()]
        rids = sorted({r["rid"] for r in R}); half = {rid: i % 2 for i, rid in enumerate(rids)}
        self.rows = [{**r, "half": half[r["rid"]], "png": (D / f"{r['name']}.png").read_bytes() if r["valid"] else None} for r in R if r["p27"] is not None]

    def run(self, J, halves):
        from scipy.stats import spearmanr
        out = {}
        for h in halves:
            L = [r for r in self.rows if r["half"] == h and r["valid"]]
            with torch.no_grad(): p = np.array([float(torch.sigmoid(J.z(io.BytesIO(r["png"]), {"instruction": r["instruction"], "items": r["items"]}, 1))) for r in L])
            q = np.array([r["p27"] for r in L]); fa = float(np.mean((p > .5) & (q < .1)))
            out["sel" if h == 0 else "rep"] = {"n": len(L), "spearman": round(float(spearmanr(p, q)[0]), 3), "false_accept": round(fa, 4), "p_mean": round(float(p.mean()), 4), "above_.8": int((p > .8).sum())}
        return out


def score_S(v, g):
    terms_ = {"val_pair_acc": v["all"], "val_hard_acc": v["hard"], "val_margin_ok": v["margin_ok"], "val_range_ge_0.7": v["range_ge_0.7"],
              "gate_spearman": max(0., g["spearman"]), "gate_no_false_accept": max(0., 1 - 5 * g["false_accept"])}
    return round(float(np.mean(list(terms_.values()))), 4), terms_


def ema_swap(ps, ema):
    old = [p.detach().clone() for p in ps]
    for p, e in zip(ps, ema): p.data.copy_(e)
    return old


def restore(ps, old):
    for p, o in zip(ps, old): p.data.copy_(o)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); A = ap.add_argument
    A("--name", required=True); A("--out-root", default=str(ROOT / "data/ruler/grid")); A("--n-train", type=int, default=500); A("--n-val", type=int, default=100); A("--epochs", type=int, default=2); A("--limit", type=int, default=0)
    A("--lr", type=float, default=5e-5); A("--rank", type=int, default=32); A("--dropout", type=float, default=.05); A("--accum", type=int, default=4); A("--size", type=int, default=1000)
    A("--wd", type=float, default=.01); A("--warmup", type=int, default=10); A("--ema", type=float, default=.98); A("--seed", type=int, default=0)
    A("--top", type=float, default=.9); A("--prim", type=float, default=.10); A("--cap", type=float, default=.15); A("--tol", type=float, default=.05)
    A("--margin", type=float, default=.6); A("--w-margin", type=float, default=2.); A("--w-hard", type=float, default=1.); A("--w-range", type=float, default=1.); A("--range-min", type=float, default=.7)
    a = ap.parse_args(); out = Path(a.out_root) / a.name; out.mkdir(parents=True, exist_ok=True); json.dump(vars(a), open(out / "config.json", "w"), indent=1)
    random.seed(0); torch.manual_seed(a.seed); tr, te = T4.load(3); random.shuffle(tr); va, tr = tr[:a.n_val], tr[a.n_val:][:a.n_train]
    if a.limit: tr, va, te = tr[:a.limit], va[:a.limit], te[:a.limit]
    gate = Gate(); J = Judge("Qwen/Qwen3.5-0.8B", a.rank, a.size, "cuda", a.dropout); ps = [p for p in J.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=a.lr, weight_decay=a.wd); nsteps = a.epochs * -(-len(tr) // a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1., (t + 1) / a.warmup) * (.1 + .9 * .5 * (1 + np.cos(np.pi * min(1., t / nsteps)))))
    ema = [p.detach().clone() for p in ps]
    import os, mlflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    if not mlflow.get_experiment_by_name(EXPERIMENT): mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "data/mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT); mlflow.start_run(run_name=a.name); mlflow.log_params({**vars(a), "n_train_actual": len(tr), "model": "Qwen3.5-0.8B"})

    def evaluate(final):
        old = ema_swap(ps, ema); J.model.eval(); res = {}
        try:
            with torch.no_grad():
                Zv = [scores(J, s).cpu().numpy() for s in va]; v = series_metrics(va, Zv, a); g = gate.run(J, (0, 1) if final else (0,))
                S, comp = score_S(v, g["sel"]); res = {"S": S, "S_terms": comp, "val": v, "gate": g}
                if final:
                    Zt = [scores(J, s).cpu().numpy() for s in te]; res["test"] = series_metrics(te, Zt, a); res["Zt"] = Zt; res["Zv"] = Zv
                    J.model.save_pretrained(out / "adapter")
        finally:
            restore(ps, old); J.model.train()
        return res
    step = 0; run = []; t0 = time.time(); hist = []
    for ep in range(1, a.epochs + 1):
        random.shuffle(tr); J.model.train()
        for i, s in enumerate(tr):
            s["t"] = levels_target(s, a.top, a.cap); z = scores(J, s); parts, L = terms(s, z, a); (L / a.accum).backward(); run.append([float(L.detach())] + [float(x.detach()) for x in parts.values()])
            if (i + 1) % a.accum and i + 1 < len(tr): continue
            torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step(); sched.step(); opt.zero_grad(); step += 1
            with torch.no_grad():
                for p, e in zip(ps, ema): e.mul_(a.ema).add_(p.detach(), alpha=1 - a.ema)
            if step % 10 == 0:
                m = np.mean(run, 0); run = []; mlflow.log_metrics({"train/loss": m[0], "train/list": m[1], "train/cal": m[2], "train/margin": m[3], "train/range": m[4], "train/lr": sched.get_last_lr()[0]}, step=step)
                print(f"epoch {ep} step {step}/{nsteps} loss {m[0]:.3f} (list {m[1]:.3f} cal {m[2]:.3f} margin {m[3]:.3f} range {m[4]:.3f}) {time.time() - t0:.0f}s", flush=True)
        final = ep == a.epochs; r = evaluate(final); hist.append({"epoch": ep, "S": r["S"]})
        mlflow.log_metrics({"S": r["S"], **{f"S_term/{k}": v for k, v in r["S_terms"].items()}, **{f"val/{k}": v for k, v in r["val"].items() if isinstance(v, (int, float)) and v == v}, **{f"gate_sel/{k}": v for k, v in r["gate"]["sel"].items()}}, step=ep)
        print(f"EPOCH {ep} S={r['S']} terms={json.dumps(r['S_terms'])} gate={json.dumps(r['gate'])}", flush=True)
    for k, v in r["test"].items():
        if isinstance(v, (int, float)) and v == v: mlflow.log_metric(f"test/{k}", v)
    for k, v in r["gate"]["rep"].items(): mlflow.log_metric(f"gate_rep/{k}", v)
    rs = random.Random(1); ie = rs.sample(range(len(te)), min(6, len(te))); iv = rs.sample(range(len(va)), min(2, len(va)))
    T4.log_examples(mlflow, "final", [te[i] for i in ie], [r["Zt"][i] for i in ie]); T4.log_examples(mlflow, "final", [va[i] for i in iv], [r["Zv"][i] for i in iv]); T4.log_dist(mlflow, "final", te, r["Zt"])
    res = {"name": a.name, "S": r["S"], "S_terms": r["S_terms"], "val": r["val"], "test": r["test"], "gate": r["gate"], "history": hist, "seconds": round(time.time() - t0), "config": vars(a)}
    json.dump(res, open(out / "result.json", "w"), indent=1); mlflow.set_tag("S", str(r["S"])); mlflow.log_metric("seconds", res["seconds"]); mlflow.end_run(); print("DONE", a.name, "S", r["S"], flush=True)
