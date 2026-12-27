"""Evaluate judge v5 vs v4: (a) positive-rubric accuracy unchanged? (b) noise recall (V10 test) by kind/count (c) false-positive rate on clean ColorSVG.
usage: judge_v5_eval.py [judge_dir=data/checkpoints/judge_v5]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from svg_drawer.common.config import load_config
from svg_drawer.judge.pointwise.evaluate import report, tune_tau
from svg_drawer.judge.pointwise.infer import Judge
from svg_drawer.judge.noise import NEG_STATEMENTS

def main():
    jd = Path(sys.argv[1] if len(sys.argv) > 1 else "data/checkpoints/judge_v5"); cfg = load_config()
    pairs = pd.read_parquet("data/p3/v5/pairs_balanced.parquet"); fp = pd.read_parquet("data/p3/v5/fp_clean_set.parquet")
    st = NEG_STATEMENTS["speckle"]; res = {}
    for tag, d in (("v4", Path("data/checkpoints/judge_v4")), (jd.name, jd)):
        J = Judge(cfg["judge"]["model"], adapter=str(d), batch_size=32)
        te = pairs[(pairs.split == "test")].reset_index(drop=True)
        p = np.asarray(J.p_yes([open(x, "rb").read() for x in te.image_path], te.statement.tolist()))
        pf = np.asarray(J.p_yes([open(x, "rb").read() for x in fp.image_path], [st] * len(fp)))
        res[tag] = (te.assign(p=p), pf); del J
        import torch; torch.cuda.empty_cache()
    for tag, (te, pf) in res.items():
        print(f"\n===== {tag} =====")
        pos = te[te.variation_type != "V10"]; y = pos.label.to_numpy(bool); tau = float((jd / "tau.txt").read_text()) if tag != "v4" else 0.51
        pred = pos.p.to_numpy() > tau
        print(f"positive rubrics (V0-V9 test, n={len(pos)}), tau={tau}: balanced acc {((pred[y].mean() + (~pred[~y]).mean()) / 2):.4f}  TPR {pred[y].mean():.3f}  TNR {(~pred[~y]).mean():.3f}")
        n = te[te.variation_type == "V10"].copy(); n["n"] = n.mutation.fillna("").str.split(":").str[-1].astype(float, errors="ignore")
        n["kind"] = n.mutation.fillna("").str.split(":").str[0]
        cal, rep = pf.p[: 0] if False else None, None
        half = len(fp) // 2; pc, pr = pf[:half], pf[half:]
        cand = np.unique(np.concatenate([np.linspace(0.02, 0.98, 97), [0.51]]))
        tau_n = next((t for t in cand if (pc > t).mean() <= 0.0005), 0.99)       # smallest tau with <=0.05% FP on calibration half
        for name, t in (("tau=0.51", 0.51), (f"tau_neg={tau_n:.2f} (FP<=0.05% on calib half)", tau_n)):
            noisy = n[n.label]; clean = n[~n.label]
            print(f"-- {name}: noise recall {np.mean(noisy.p > t):.4f} (n={len(noisy)})  clean-pair FP {np.mean(clean.p > t):.4f}  ColorSVG FP held-out half {np.mean(pr > t):.4%} (n={len(pr)}, {int((pr > t).sum())} imgs)  calib-half FP {np.mean(pc > t):.4%}")
        noisy = n[n.label].assign(hit=lambda x: x.p > tau_n); noisy["nb"] = pd.cut(noisy.n, [0, 50, 100, 200, 300, 600])
        print("recall by kind:\n", noisy.groupby("kind").hit.agg(["mean", "size"]).round(3).to_string()); print("recall by count:\n", noisy.groupby("nb", observed=True).hit.agg(["mean", "size"]).round(3).to_string())
        if tag != "v4": (jd / "tau_neg.txt").write_text(str(tau_n)); pd.DataFrame({"seed_id": fp.seed_id, "p": pf}).to_parquet(jd / "fp_scores.parquet")

if __name__ == "__main__":
    main()
