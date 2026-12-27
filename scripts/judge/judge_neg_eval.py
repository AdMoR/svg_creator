"""Evaluate negative-rubric detection for one or more judges on both statements.
usage: judge_neg_eval.py <judge_dir> [<judge_dir> ...]   (judge 'v4' = data/checkpoints/judge_v4)
Reports: positive-rubric accuracy (V0-V9 test), recall per statement/kind on test, FP on clean ColorSVG (calibration half picks tau_neg<=0.05% FP, other half reports)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from svg_drawer.common.config import load_config
from svg_drawer.judge.pointwise.infer import Judge
from svg_drawer.judge.noise import NEG_STATEMENTS

def probs(J, paths, st):
    return np.asarray(J.p_yes([open(x, "rb").read() for x in paths], [st] * len(paths)))

def main():
    cfg = load_config(); pairs = pd.read_parquet("data/p3/v7/pairs_balanced.parquet"); fp = pd.read_parquet("data/p3/v5/fp_clean_set.parquet")
    te = pairs[pairs.split == "test"].reset_index(drop=True); half = len(fp) // 2
    for d in sys.argv[1:]:
        d = Path(d); tag = d.name; J = Judge(cfg["judge"]["model"], adapter=str(d), batch_size=16)
        tau = float((d / "tau.txt").read_text()); print(f"\n================ {tag} (tau={tau}) ================")
        pos = te[~te.variation_type.isin(["V10", "V11", "V12", "V13", "V13s", "V14", "V15"])]
        p = np.asarray(J.p_yes([open(x, "rb").read() for x in pos.image_path], pos.statement.tolist())); y = pos.label.to_numpy(bool); pr = p > tau
        print(f"positive rubrics (n={len(pos)}): balanced acc {((pr[y].mean() + (~pr[~y]).mean()) / 2):.4f}  TPR {pr[y].mean():.3f}  TNR {(~pr[~y]).mean():.3f}")
        out = {}
        for key, vt in (("speckle", "V10"), ("chaos", "V11"), ("unrecognisable", "V13")):
            st = NEG_STATEMENTS[key]; pf = probs(J, fp.image_path, st); pc, prr = pf[:half], pf[half:]
            tn = next((t for t in np.linspace(0.02, 0.99, 98) if (pc > t).mean() <= 0.0005), 0.99)
            sub = te[(te.variation_type == vt) & (te.statement == st)]
            ps = probs(J, sub.image_path, st); sub = sub.assign(p=ps, kind=sub.mutation.fillna("clean").str.split(":").str[0])
            neg_cross = te[(te.variation_type == {"speckle": "V11", "chaos": "V10", "unrecognisable": "V10"}[key]) & te.label & ~te.mutation.fillna("").str.startswith("blank")]
            pcross = probs(J, neg_cross.image_path, st)
            print(f"\n-- rubric '{key}': tau_neg={tn:.2f} (FP<=0.05% on calibration half)")
            for name, t in (("tau 0.51", 0.51), (f"tau_neg {tn:.2f}", tn)):
                print(f"   {name}: recall {np.mean(sub[sub.label].p > t):.4f} (n={int(sub.label.sum())}) | clean-pair FP {np.mean(sub[~sub.label].p > t):.4f} | ColorSVG FP held-out half {np.mean(prr > t):.4%} ({int((prr > t).sum())}/{len(prr)}) | fires on the OTHER noise type: {np.mean(pcross > t):.3f}")
            print("   recall by kind @tau_neg:", sub[sub.label].assign(h=lambda x: x.p > tn).groupby("kind").h.agg(["mean", "size"]).round(3).to_dict("index"))
            if key == "unrecognisable":
                hn = te[te.variation_type == "V13s"]; ph = probs(J, hn.image_path, st); ch = te[te.variation_type == "V14"]; pch = probs(J, ch.image_path, st)
                for name, t in (("tau 0.51", 0.51), (f"tau_neg {tn:.2f}", tn)):
                    print(f"   {name}: simple REAL icons (<=4 paths) fire {np.mean(ph > t):.4f} (n={len(hn)}) | chaos pictures fire (should: yes) {np.mean(pch > t):.3f} (n={len(ch)}) | speckle-on-drawing fires (col 'OTHER noise type' above)")
                fs = fp.assign(p=pf); print("   ColorSVG FP by set:", {"ref": float((pf[fp.seed_id.str.startswith('ref_')] > tn).mean()), "all": float((pf > tn).mean())})
            out[key] = tn; pd.DataFrame({"seed_id": fp.seed_id, "p": pf}).to_parquet(d / f"fp_scores_{key}.parquet")
        (d / "tau_neg.json").write_text(__import__("json").dumps(out))
        del J; import torch; torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
