"""Judge training v7 (loss-balance grid). listwise5 loss with every term weighted and new options:
 - ranking weight --w-rank (ListMLE over the non-hard levels), calibration weight --w-cal;
 - natural-positive hinge --w-nat: the finished (real) drawing must reach P(yes) >= --nat-min (default .8), no upper pull; when w-nat > 0 the finished level leaves the calibration band;
 - sample-type ratios: each level type of a series is kept with probability --q-hard (-5), --q-neg (-4..-1), --q-prim (0), --q-mid (intermediate real parts); the finished drawing is always kept;
   --csvg-frac = share of ColorSVG series among the n-train series (rest: paper series);
 - extra sub-losses: --w-mism (the finished drawing scored under ANOTHER series' instruction must stay below --cap: kills instruction-independent shortcuts such as "black bold shape"),
   --w-recol (hue-shifted finished drawing keeps its score: kills colour shortcuts), --w-adj (adjacent real levels must differ by >= --adj-margin in P(yes): sharpens close levels);
 - selection score S = mean of 7 terms: val pair acc, val hard acc, val margin ok, val range >= .7, gate spearman, gate no-false-accept, gate AUC for "27B >= .1" (23 of 216 selection drawings) (2*AUC-1); gate = 480 policy drawings scored by the 27B, selection half only for S.
usage: ruler_train_listwise7.py --name N [--out-root data/ruler/lossgrid] [--n-train 500] [--epochs 2] ...  (defaults = best config of the first grid)"""
import argparse, io, json, random, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]
import ruler_train_listwise4 as T4
import ruler_train_listwise5 as T5
from ruler_train_listwise5 import scores, levels_target, series_metrics, ema_swap, restore, ent
from ruler_train_pairjudge import Judge
EXPERIMENT = "svg_drawer/judge_loss_v7"


def thin(s, a, rng):
    """Keep each non-finished level with the probability of its type; at least two levels remain."""
    lv = s["lv"]; q = {-5: a.q_hard, -4: a.q_neg, -3: a.q_neg, -2: a.q_neg, -1: a.q_neg, 0: a.q_prim}
    keep = [i for i, l in enumerate(lv) if i == len(lv) - 1 or rng.random() < q.get(l, a.q_mid)]
    if len(keep) < 2: keep = sorted(set(keep) | {0})
    return {**s, "lv": [lv[i] for i in keep], "paths": [s["paths"][i] for i in keep]}


def terms7(s, z, a):
    lv = s["lv"]; p = torch.sigmoid(z); h = lv[0] == -5; base = list(range(1 if h else 0, len(lv))); pos = [i for i, l in enumerate(lv) if l >= 0]
    o = z[base].flip(0); lm = sum(torch.logsumexp(o[i:], 0) - o[i] for i in range(len(o) - 1)) / max(len(o) - 1, 1) if len(o) > 1 else z.new_zeros(())
    if h: lm = lm + a.w_hard * F.softplus(z[0] - z[pos]).mean()
    te = T5.tgt_eff(p, s, a).to(z.device); ce = F.binary_cross_entropy_with_logits(z, te, reduction="none") - torch.stack([ent(t) for t in te])
    cb = base[:-1] if a.w_nat > 0 else base
    cal = (ce[cb].mean() if cb else z.new_zeros(())) + (a.w_hard * .5 * ce[0] if h else 0.)
    nat = F.relu(a.nat_min - p[-1]) ** 2
    ng = [i for i, l in enumerate(lv) if l in (-4, -5)]; mg = (F.relu(a.margin - (p[-1] - p[ng])) ** 2).mean() if ng else z.new_zeros(())
    rng = F.relu(a.range_min - (p.max() - p.min())) ** 2
    adj = F.relu(a.adj_margin - (p[pos][1:] - p[pos][:-1])).mean() if len(pos) > 1 else z.new_zeros(())
    parts = {"rank": lm, "cal": cal, "nat": nat, "margin": mg, "range": rng, "adj": adj}
    return parts, a.w_rank * lm + a.w_cal * cal + a.w_nat * nat + a.w_margin * mg + a.w_range * rng + a.w_adj * adj


def hue_shift(path, rng):
    from PIL import Image
    im = Image.open(path).convert("RGB").convert("HSV"); A = np.array(im); A[..., 0] = (A[..., 0].astype(int) + rng.randint(40, 215)) % 256
    b = io.BytesIO(); Image.fromarray(A, "HSV").convert("RGB").save(b, "PNG"); b.seek(0); return b


class Gate7(T5.Gate):
    def run(self, J, halves):
        from scipy.stats import spearmanr, rankdata
        out = {}
        for h in halves:
            L = [r for r in self.rows if r["half"] == h and r["valid"]]
            with torch.no_grad(): p = np.array([float(torch.sigmoid(J.z(io.BytesIO(r["png"]), {"instruction": r["instruction"], "items": r["items"]}, 1))) for r in L])
            q = np.array([r["p27"] for r in L]); fa = float(np.mean((p > .5) & (q < .1))); y = q >= .1; npos, nneg = int(y.sum()), int((~y).sum())
            auc = float((rankdata(p)[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)) if npos >= 3 and nneg >= 3 else .5
            out["sel" if h == 0 else "rep"] = {"n": len(L), "spearman": round(float(spearmanr(p, q)[0]), 3), "false_accept": round(fa, 4), "auc_27b_ge_.1": round(auc, 3), "n_pos": npos, "p_mean": round(float(p.mean()), 4), "above_.8": int((p > .8).sum())}
        return out


def score_S(v, g):
    t = {"val_pair_acc": v["all"], "val_hard_acc": v["hard"], "val_margin_ok": v["margin_ok"], "val_range_ge_0.7": v["range_ge_0.7"], "gate_spearman": max(0., g["spearman"]),
         "gate_no_false_accept": max(0., 1 - 5 * g["false_accept"]), "gate_auc": max(0., 2 * g["auc_27b_ge_.1"] - 1)}
    return round(float(np.mean(list(t.values()))), 4), t


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); A = ap.add_argument
    A("--name", required=True); A("--out-root", default=str(ROOT / "data/ruler/lossgrid")); A("--n-train", type=int, default=500); A("--n-val", type=int, default=100); A("--epochs", type=int, default=2); A("--limit", type=int, default=0)
    A("--lr", type=float, default=3e-5); A("--rank", type=int, default=64); A("--dropout", type=float, default=.05); A("--accum", type=int, default=4); A("--size", type=int, default=1000)
    A("--wd", type=float, default=.01); A("--warmup", type=int, default=10); A("--ema", type=float, default=.98); A("--seed", type=int, default=0)
    A("--top", type=float, default=.9); A("--prim", type=float, default=.10); A("--cap", type=float, default=.15); A("--tol", type=float, default=.05)
    A("--margin", type=float, default=.3); A("--w-margin", type=float, default=3.); A("--w-hard", type=float, default=1.); A("--w-range", type=float, default=1.); A("--range-min", type=float, default=.7)
    A("--w-rank", type=float, default=1.); A("--w-cal", type=float, default=1.); A("--w-nat", type=float, default=0.); A("--nat-min", type=float, default=.8)
    A("--q-hard", type=float, default=1.); A("--q-neg", type=float, default=1.); A("--q-prim", type=float, default=1.); A("--q-mid", type=float, default=1.); A("--csvg-frac", type=float, default=.5)
    A("--w-mism", type=float, default=0.); A("--w-recol", type=float, default=0.); A("--w-adj", type=float, default=0.); A("--adj-margin", type=float, default=.03)
    a = ap.parse_args(); out = Path(a.out_root) / a.name; out.mkdir(parents=True, exist_ok=True); json.dump(vars(a), open(out / "config.json", "w"), indent=1)
    random.seed(0); torch.manual_seed(a.seed); tr, te = T4.load(3); random.shuffle(tr); va, tr = tr[:a.n_val], tr[a.n_val:]
    rs = random.Random(a.seed + 7); cs = [s for s in tr if s["pid"].startswith("csvg_")]; pp = [s for s in tr if not s["pid"].startswith("csvg_")]; nc = round(a.n_train * a.csvg_frac)
    tr = rs.sample(cs, min(nc, len(cs))) + rs.sample(pp, min(a.n_train - nc, len(pp))); rs.shuffle(tr)
    if a.limit: tr, va, te = tr[:a.limit], va[:a.limit], te[:a.limit]
    pool = list(tr); gate = Gate7(); J = Judge("Qwen/Qwen3.5-0.8B", a.rank, a.size, "cuda", a.dropout); ps = [p for p in J.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=a.lr, weight_decay=a.wd); nsteps = a.epochs * -(-len(tr) // a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1., (t + 1) / a.warmup) * (.1 + .9 * .5 * (1 + np.cos(np.pi * min(1., t / nsteps)))))
    ema = [p.detach().clone() for p in ps]
    import os, mlflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    if not mlflow.get_experiment_by_name(EXPERIMENT): mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "data/mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT); mlflow.start_run(run_name=a.name); mlflow.log_params({**vars(a), "n_train_actual": len(tr), "n_csvg": sum(s["pid"].startswith("csvg_") for s in tr), "model": "Qwen3.5-0.8B"})

    def evaluate(final):
        old = ema_swap(ps, ema); J.model.eval(); res = {}
        try:
            with torch.no_grad():
                Zv = [scores(J, s).cpu().numpy() for s in va]; v = series_metrics(va, Zv, a); g = gate.run(J, (0, 1) if final else (0,))
                S, comp = score_S(v, g["sel"]); res = {"S": S, "S_terms": comp, "val": v, "gate": g}
                if final:
                    Zt = [scores(J, s).cpu().numpy() for s in te]; res["test"] = series_metrics(te, Zt, a); res["Zt"] = Zt; res["Zv"] = Zv; J.model.save_pretrained(out / "adapter")
        finally:
            restore(ps, old); J.model.train()
        return res
    step = 0; run = []; t0 = time.time(); hist = []; rng = random.Random(a.seed + 11); names = ["rank", "cal", "nat", "margin", "range", "adj"]
    for ep in range(1, a.epochs + 1):
        random.shuffle(tr); J.model.train()
        for i, s0 in enumerate(tr):
            s = thin(s0, a, rng); s["t"] = levels_target(s, a.top, a.cap); z = scores(J, s); parts, L = terms7(s, z, a); extra = [0., 0.]
            if a.w_mism > 0:
                o = rng.choice(pool)
                while o["pid"] == s["pid"]: o = rng.choice(pool)
                pm = torch.sigmoid(J.z(s["paths"][-1], o["r"], 1)); lm_ = F.relu(pm - a.cap) ** 2; L = L + a.w_mism * lm_; extra[0] = float(lm_.detach())
            if a.w_recol > 0:
                pa = torch.sigmoid(J.z(hue_shift(s["paths"][-1], rng), s["r"], 1)); lr_ = (pa - torch.sigmoid(z[-1]).detach()) ** 2; L = L + a.w_recol * lr_; extra[1] = float(lr_.detach())
            (L / a.accum).backward(); run.append([float(L.detach())] + [float(parts[k].detach()) for k in names] + extra)
            if (i + 1) % a.accum and i + 1 < len(tr): continue
            torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step(); sched.step(); opt.zero_grad(); step += 1
            with torch.no_grad():
                for p, e in zip(ps, ema): e.mul_(a.ema).add_(p.detach(), alpha=1 - a.ema)
            if step % 10 == 0:
                m = np.mean(run, 0); run = []; mlflow.log_metrics({"train/loss": m[0], **{f"train/{k}": m[j + 1] for j, k in enumerate(names + ["mism", "recol"])}, "train/lr": sched.get_last_lr()[0]}, step=step)
                print(f"epoch {ep} step {step}/{nsteps} loss {m[0]:.3f} " + " ".join(f"{k} {m[j + 1]:.3f}" for j, k in enumerate(names + ["mism", "recol"])) + f" {time.time() - t0:.0f}s", flush=True)
        final = ep == a.epochs; r = evaluate(final); hist.append({"epoch": ep, "S": r["S"]})
        mlflow.log_metrics({"S": r["S"], **{f"S_term/{k}": v for k, v in r["S_terms"].items()}, **{f"val/{k}": v for k, v in r["val"].items() if isinstance(v, (int, float)) and v == v},
                            **{f"gate_sel/{k}": v for k, v in r["gate"]["sel"].items()}}, step=ep)
        print(f"EPOCH {ep} S={r['S']} terms={json.dumps(r['S_terms'])} gate={json.dumps(r['gate'])}", flush=True)
    for k, v in r["test"].items():
        if isinstance(v, (int, float)) and v == v: mlflow.log_metric(f"test/{k}", v)
    for k, v in r["gate"]["rep"].items(): mlflow.log_metric(f"gate_rep/{k}", v)
    res = {"name": a.name, "S": r["S"], "S_terms": r["S_terms"], "val": r["val"], "test": r["test"], "gate": r["gate"], "history": hist, "seconds": round(time.time() - t0), "config": vars(a)}
    json.dump(res, open(out / "result.json", "w"), indent=1); mlflow.set_tag("S", str(r["S"])); mlflow.log_metric("seconds", res["seconds"]); mlflow.end_run(); print("DONE", a.name, "S", r["S"], flush=True)
