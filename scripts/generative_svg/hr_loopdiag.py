"""Loop diagnosis on truncated generations. usage: hr_loopdiag.py <eval_dir_name>"""
import re, sys, collections
import numpy as np, pandas as pd
d = pd.read_parquet(f"data/hr/eval/{sys.argv[1]}/outputs.parquet")
t = d[d.truncated].copy()
def loop(s, maxp=600):
    tail = s[-1500:]
    for p in range(1, maxp):
        if len(tail) > 3 * p and tail[-(3 * p):-(2 * p)] == tail[-(2 * p):-p] == tail[-p:]:
            # walk back to onset
            i = len(s) - p
            while i - 1 >= 0 and s[i - 1] == s[i - 1 + p]: i -= 1
            return p, i
    return None, None
rows = []
for r in t.itertuples():
    s = r.completion; p, i = loop(s)
    if p is None: rows.append(dict(cfg=r.cfg_id, loop=False, n=r.n_tokens)); continue
    unit = s[i:i + p]
    ctx = s[:i]
    in_d = ctx.rfind(' d="') > ctx.rfind('"/>') and ctx.rfind(' d="') > ctx.rfind('" ')+0 if False else (ctx.count('d="') > 0 and ctx[ctx.rfind('d="'):].find('"', 3) == -1)
    rows.append(dict(cfg=r.cfg_id, loop=True, n=r.n_tokens, period=p, onset=i, onset_frac=i / len(s), paths_before=ctx.count("<path"),
                     in_d=in_d, unit=unit[:80], reps=(len(s) - i) / p, onset_chars=i,
                     unit_has_tag=("<path" in unit), unit_digits=bool(re.fullmatch(r"[\d\.\sMLCAZ\-]+", unit))))
R = pd.DataFrame(rows)
print("truncated:", len(R), " loops:", R["loop"].sum())
L = R[R["loop"]]
print(L.groupby("cfg").agg(n=("loop", "size"), period_med=("period", "median"), onset_med=("onset", "median"), onset_frac=("onset_frac", "median"), paths_before=("paths_before", "median"), in_d=("in_d", "mean"), unit_has_tag=("unit_has_tag", "mean")))
print("\nperiod distribution:", L.period.describe().round(0).to_dict())
print("period<=12:", (L.period <= 12).mean().round(2), " 13-60:", ((L.period > 12) & (L.period <= 60)).mean().round(2), ">60:", (L.period > 60).mean().round(2))
print("\nmost common loop units:"); print(L.unit.value_counts().head(12))
print("\nonset in chars quantiles:", L.onset.quantile([.1, .25, .5, .75, .9]).round(0).to_dict())
# compare onset position with length of valid outputs
v = d[~d.truncated]; print("valid output n_tokens quantiles:", v.n_tokens.quantile([.5, .9, .99]).round(0).to_dict())
R.to_parquet(f"data/hr/eval/{sys.argv[1]}/loopdiag.parquet")
