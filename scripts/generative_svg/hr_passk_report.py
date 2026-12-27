import numpy as np, pandas as pd
D = "data/hr/eval/"
def passk(c, n, k):  # unbiased pass@k from c successes of n
    return 1.0 if n - c < k else 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))
out = []
for name, f in [("base", "grid_passk_base"), ("sft50k", "grid_passk_sft")]:
    r = pd.read_parquet(D + f + "/scored.parquet"); g = r.groupby("seed_id")
    n = g.size().iloc[0]; c = g.r0.apply(lambda x: int((x > 0).sum()))
    row = dict(model=name, prompts=len(c), n=n, valid_rate=(r.r0 > 0).mean(), truncated=r.truncated.mean(),
               no_valid_in_25=(c == 0).mean(), best_score_mean=g.score.max().mean(), mean_score=r.score.mean(),
               best_score_median=g.score.max().median(), best_ge_0_3=(g.score.max() >= .3).mean(), best_ge_0_5=(g.score.max() >= .5).mean())
    for k in (1, 5, 10, 25): row[f"valid@{k}"] = np.mean([passk(x, n, k) for x in c])
    out.append(row)
t = pd.DataFrame(out).set_index("model").T; print(t.round(3).to_string()); t.round(4).to_csv(D + "passk_summary.csv")
