"""Score real samples with the v6 negative rubrics. usage: hr_negscore.py <eval_dir_name> [<eval_dir_name> ...]
Adds neg_speckle_p, neg_chaos_p, neg_speckle, neg_chaos, n_neg, score_neg (= score - 0.33*n_neg) to data/hr/eval/<name>/scored_neg.parquet.
Positive items keep the judge-v4 verdicts already stored; thresholds: speckle 0.51, chaos 0.71 (judge_v6)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from svg_drawer.common.config import load_config
from svg_drawer.judge.pointwise.infer import Judge
from svg_drawer.judge.noise import NEG_STATEMENTS
JD = Path("data/checkpoints/judge_v7")
TAU = json.loads((JD / "tau_neg.json").read_text()) if (JD / "tau_neg.json").exists() else {"speckle": 0.51, "chaos": 0.71, "unrecognisable": 0.51}

def main():
    J = Judge(load_config()["judge"]["model"], adapter=str(JD), batch_size=16)
    for name in sys.argv[1:]:
        E = Path("data/hr/eval") / name; r = pd.read_parquet(E / "scored.parquet").reset_index(drop=True)
        idx = [i for i in range(len(r)) if r.r0[i] and (E / "renders" / f"{i}.png").exists()]
        pngs = [(E / "renders" / f"{i}.png").read_bytes() for i in idx]
        for k, st in NEG_STATEMENTS.items():
            p = np.full(len(r), np.nan); p[idx] = J.p_yes(pngs, [st] * len(pngs)); r[f"neg_{k}_p"] = p; r[f"neg_{k}"] = p > TAU[k]
        r["n_neg"] = sum(r[f"neg_{k}"].astype(int) for k in NEG_STATEMENTS)
        r["score_neg"] = r.score - 0.33 * r.n_neg                       # invalid SVGs keep 0 (no penalty on top of 0)
        r.loc[~r.r0.astype(bool), "score_neg"] = 0.0
        r.to_parquet(E / "scored_neg.parquet"); print(name, "done", len(idx), flush=True)

if __name__ == "__main__":
    main()
