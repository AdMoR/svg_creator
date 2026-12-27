"""Evaluate tier statements (T1 resembles / T2 precise / T3 fine details) for judges. usage: judge_tier_eval.py <judge_dir>...
Per tier on the test split (incl. 4 held-out subjects): AUC, balanced accuracy at a val-tuned threshold, and monotonicity (share of images where p1>=p2>=p3)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from svg_drawer.common.config import load_config
from svg_drawer.judge.pointwise.infer import Judge

def bal(y, pr): return ((pr[y].mean() if y.any() else 0) + ((~pr[~y]).mean() if (~y).any() else 0)) / 2

def main():
    P = pd.read_parquet("data/p3/v8/pairs_balanced.parquet"); P = P[P.variation_type.str.startswith("V16_T")]
    for d in sys.argv[1:]:
        d = Path(d); J = Judge(load_config()["judge"]["model"], adapter=str(d), batch_size=16); print(f"\n================ {d.name} ================")
        out = {}
        for sp in ("val", "test"):
            s = P[P.split == sp].reset_index(drop=True); s["p"] = J.p_yes([open(x, "rb").read() for x in s.image_path], s.statement.tolist()); out[sp] = s
        held = {"bell", "sneaker", "snowman", "jar"}; tau_t = {}
        for k in (1, 2, 3):
            v = out["val"][out["val"].variation_type == f"V16_T{k}"]; ts = np.linspace(0.02, 0.98, 97); tau_t[k] = float(ts[int(np.argmax([bal(v.label.to_numpy(bool), v.p.to_numpy() > t) for t in ts]))])
            t = out["test"][out["test"].variation_type == f"V16_T{k}"].copy(); t["subj"] = t.mutation.str.split(":").str[0]; y = t.label.to_numpy(bool)
            h = t.subj.isin(held).to_numpy()
            print(f"T{k}: val-tuned tau {tau_t[k]:.2f} | test AUC {roc_auc_score(y, t.p):.3f} bal.acc {bal(y, t.p.to_numpy() > tau_t[k]):.3f} (pos rate {y.mean():.2f}) | held-out subjects AUC {roc_auc_score(y[h], t.p[h]) if len(set(y[h])) > 1 else float('nan'):.3f} bal.acc {bal(y[h], t.p.to_numpy()[h] > tau_t[k]):.3f} | seen subjects AUC {roc_auc_score(y[~h], t.p[~h]):.3f}")
        t = out["test"].assign(img=lambda x: x.seed_id, k=lambda x: x.variation_type.str[-1].astype(int)).pivot(index="img", columns="k", values="p")
        print(f"monotone p1>=p2>=p3 on {len(t)} test images: {((t[1] >= t[2]) & (t[2] >= t[3])).mean():.3f} | mean p per tier: {t.mean().round(3).to_dict()}")
        g = out["test"].assign(kind=lambda x: x.mutation.str.split(":").str[1] + ":" + x.mutation.str.split(":").str[2]); g["tau"] = g.variation_type.str[-1].astype(int).map(tau_t)
        g["yes"] = g.p > g.tau; print("share 'yes' by image type x tier:\n", g.assign(k=g.variation_type.str[-1]).groupby(["kind", "k"]).yes.mean().unstack().round(2).to_string())
        (d / "tau_tier.json").write_text(__import__("json").dumps(tau_t)); del J; import torch; torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
