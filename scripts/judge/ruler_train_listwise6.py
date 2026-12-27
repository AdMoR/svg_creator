"""Judge training v6 = listwise5 loss/targets with a long schedule and EARLY STOPPING on the validation loss.
 - validation every --eval-every epochs (default 0.25) on --n-val held-out series with the EMA weights: validation loss = the training loss (list + cal + margin + range) averaged over series, plus the usual metrics and the policy-drawing gate (selection half, for information);
 - stops when the validation loss has not improved for --patience epochs (default 0.5 = two evaluations), or at --max-epochs;
 - the best EMA weights are kept (out/best_adapter, updated at every improvement); at the end the best weights get the full evaluation (test series + both gate halves) and are saved as out/adapter;
 - resumable: out/state.pt holds weights, EMA, optimizer, scheduler and counters at every evaluation (rerun the same command to continue);
 - LR: warm-up then cosine to 10 % over --horizon epochs, then constant at the floor.
usage: ruler_train_listwise6.py --name N [--out-root data/ruler/big] [--max-epochs 20] [--eval-every .25] [--patience .5] [--n-val 400] + the loss/optimiser arguments of listwise5"""
import argparse, json, math, random, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]
import ruler_train_listwise4 as T4
import ruler_train_listwise5 as T5
from ruler_train_listwise5 import terms, scores, levels_target, series_metrics, Gate, score_S, ema_swap, restore
from ruler_train_pairjudge import Judge
EXPERIMENT = "svg_drawer/judge_big_v6"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); A = ap.add_argument
    A("--name", required=True); A("--out-root", default=str(ROOT / "data/ruler/big")); A("--n-val", type=int, default=400); A("--max-epochs", type=float, default=20); A("--limit", type=int, default=0)
    A("--eval-every", type=float, default=.25); A("--patience", type=float, default=.5); A("--horizon", type=float, default=6.); A("--min-delta", type=float, default=0.)
    A("--lr", type=float, default=3e-5); A("--rank", type=int, default=64); A("--dropout", type=float, default=.05); A("--accum", type=int, default=4); A("--size", type=int, default=1000)
    A("--wd", type=float, default=.01); A("--warmup", type=int, default=20); A("--ema", type=float, default=.98); A("--seed", type=int, default=0)
    A("--top", type=float, default=.9); A("--prim", type=float, default=.10); A("--cap", type=float, default=.15); A("--tol", type=float, default=.05)
    A("--margin", type=float, default=.3); A("--w-margin", type=float, default=3.); A("--w-hard", type=float, default=1.); A("--w-range", type=float, default=1.); A("--range-min", type=float, default=.7)
    a = ap.parse_args(); out = Path(a.out_root) / a.name; out.mkdir(parents=True, exist_ok=True); json.dump(vars(a), open(out / "config.json", "w"), indent=1)
    random.seed(0); torch.manual_seed(a.seed); tr, te = T4.load(3); random.Random(0).shuffle(tr); va, tr = tr[:a.n_val], tr[a.n_val:]
    if a.limit: tr, va, te = tr[:a.limit], va[:min(a.limit, 8)], te[:min(a.limit, 8)]
    n = len(tr); ev = max(a.accum, int(round(a.eval_every * n / a.accum)) * a.accum); pat = max(1, math.ceil(a.patience / a.eval_every - 1e-9)); steps_per_epoch = -(-n // a.accum); horizon = a.horizon * steps_per_epoch
    print(f"series: train {n} val {len(va)} test {len(te)}; eval every {ev} series ({ev / n:.3f} epoch); patience {pat} evaluations; max {a.max_epochs} epochs", flush=True)
    gate = Gate(); J = Judge("Qwen/Qwen3.5-0.8B", a.rank, a.size, "cuda", a.dropout); ps = [p for p in J.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1., (t + 1) / a.warmup) * (.1 + .9 * .5 * (1 + np.cos(np.pi * min(1., t / horizon)))))
    ema = [p.detach().clone() for p in ps]; best_ema = None; seen = 0; step = 0; best = float("inf"); bad = 0; hist = []; t0 = time.time()
    if (out / "state.pt").exists():
        st = torch.load(out / "state.pt", map_location="cuda", weights_only=False)
        for p, w in zip(ps, st["params"]): p.data.copy_(w)
        ema = st["ema"]; best_ema = st["best_ema"]; opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); seen, step, best, bad, hist = st["seen"], st["step"], st["best"], st["bad"], st["hist"]
        print(f"RESUMED at {seen} series ({seen / n:.2f} epoch), best val loss {best:.4f}", flush=True)
    import os, mlflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    if not mlflow.get_experiment_by_name(EXPERIMENT): mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "data/mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT); mlflow.start_run(run_name=a.name + (f"_resume{seen}" if seen else "")); mlflow.log_params({**vars(a), "n_train": n, "model": "Qwen3.5-0.8B"})

    def validate(final=False):
        old = ema_swap(ps, ema); J.model.eval()
        try:
            with torch.no_grad():
                for s in va: s["t"] = levels_target(s, a.top, a.cap)
                Zv, Ls = [], []
                for s in va: z = scores(J, s); Zv.append(z.cpu().numpy()); Ls.append(float(terms(s, z, a)[1]))
                v = series_metrics(va, Zv, a); g = gate.run(J, (0, 1) if final else (0,)); S, comp = score_S(v, g["sel"]); res = {"val_loss": float(np.mean(Ls)), "S": S, "S_terms": comp, "val": v, "gate": g}
                if final:
                    Zt = [scores(J, s).cpu().numpy() for s in te]; res["test"] = series_metrics(te, Zt, a); res["Zt"] = Zt; res["Zv"] = Zv
                    J.model.save_pretrained(out / "adapter")
        finally:
            restore(ps, old); J.model.train()
        return res

    def save_state():
        torch.save({"params": [p.detach().clone() for p in ps], "ema": ema, "best_ema": best_ema, "opt": opt.state_dict(), "sched": sched.state_dict(), "seen": seen, "step": step, "best": best, "bad": bad, "hist": hist}, out / "state.pt.tmp")
        (out / "state.pt.tmp").replace(out / "state.pt")

    J.model.train(); run = []; stop = False; maxseen = int(a.max_epochs * n); start_ep = seen // n
    ep = start_ep; next_eval = (seen // ev + 1) * ev
    while not stop and seen < maxseen:
        order = list(range(n)); random.Random(1000 + ep).shuffle(order); pos = seen - ep * n
        for i in range(pos, n):
            s = tr[order[i]]; s["t"] = levels_target(s, a.top, a.cap); z = scores(J, s); parts, L = terms(s, z, a); (L / a.accum).backward(); run.append([float(L.detach())] + [float(x.detach()) for x in parts.values()]); seen += 1
            if (i + 1) % a.accum and i + 1 < n: continue
            torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step(); sched.step(); opt.zero_grad(); step += 1
            with torch.no_grad():
                for p, e in zip(ps, ema): e.mul_(a.ema).add_(p.detach(), alpha=1 - a.ema)
            if step % 20 == 0:
                m = np.mean(run, 0); run = []; mlflow.log_metrics({"train/loss": m[0], "train/list": m[1], "train/cal": m[2], "train/margin": m[3], "train/range": m[4], "train/lr": sched.get_last_lr()[0]}, step=step)
                print(f"ep {seen / n:.3f} step {step} loss {m[0]:.3f} (list {m[1]:.3f} cal {m[2]:.3f} margin {m[3]:.3f} range {m[4]:.3f}) {time.time() - t0:.0f}s", flush=True)
            if seen >= next_eval or seen >= maxseen:
                next_eval = (seen // ev + 1) * ev
                r = validate(); hist.append({"epoch": round(seen / n, 3), "val_loss": round(r["val_loss"], 4), "S": r["S"]})
                better = r["val_loss"] < best - a.min_delta
                if better:
                    best = r["val_loss"]; bad = 0; best_ema = [e.detach().clone() for e in ema]; old = ema_swap(ps, ema); J.model.save_pretrained(out / "best_adapter"); restore(ps, old)
                else: bad += 1
                mlflow.log_metrics({"val/loss": r["val_loss"], "val/best_loss": best, "S": r["S"], **{f"val/{k}": v for k, v in r["val"].items() if isinstance(v, (int, float)) and v == v}, **{f"gate_sel/{k}": v for k, v in r["gate"]["sel"].items()}}, step=step)
                print(f"EVAL epoch {seen / n:.3f} val_loss {r['val_loss']:.4f} best {best:.4f} {'NEW BEST' if better else f'no improvement {bad}/{pat}'} S={r['S']} pair {r['val']['all']} full {r['val']['full']} gate_sp {r['gate']['sel']['spearman']}", flush=True)
                save_state()
                if bad >= pat or seen >= maxseen: stop = True; break
        if stop: break
        ep += 1
    print(f"STOP at epoch {seen / n:.3f}: {'early stopping' if bad >= pat else 'max epochs'}; best val loss {best:.4f}", flush=True)
    ema = best_ema if best_ema is not None else ema; r = validate(final=True)
    for k, v in r["test"].items():
        if isinstance(v, (int, float)) and v == v: mlflow.log_metric(f"test/{k}", v)
    for k, v in r["gate"]["rep"].items(): mlflow.log_metric(f"gate_rep/{k}", v)
    rs = random.Random(1); ie = rs.sample(range(len(te)), min(6, len(te))); T4.log_examples(mlflow, "final", [te[i] for i in ie], [r["Zt"][i] for i in ie]); T4.log_dist(mlflow, "final", te, r["Zt"])
    res = {"name": a.name, "stopped_epoch": round(seen / n, 3), "best_val_loss": best, "S": r["S"], "S_terms": r["S_terms"], "val": r["val"], "test": r["test"], "gate": r["gate"], "history": hist, "seconds": round(time.time() - t0), "config": vars(a)}
    json.dump(res, open(out / "result.json", "w"), indent=1); mlflow.end_run(); print("DONE", a.name, "best val loss", best, flush=True)
