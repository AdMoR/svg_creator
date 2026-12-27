import re, sys
import numpy as np, pandas as pd
d = pd.read_parquet(f"data/hr/eval/{sys.argv[1]}/outputs.parquet")
CMD = re.compile(r"[MLCAZ][^MLCAZ]*")
def last_path(s):
    i = s.rfind(' d="'); 
    return s[i + 4:] if i >= 0 else ""
def stats(dstr):
    cmds = CMD.findall(dstr); pts = []
    for c in cmds:
        nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", c)]
        if c[0] in "ML" and len(nums) >= 2: pts.append(nums[:2])
        elif c[0] == "C" and len(nums) >= 6: pts.append(nums[4:6])
    pts = np.array(pts) if pts else np.zeros((0, 2))
    step = np.linalg.norm(np.diff(pts, axis=0), axis=1) if len(pts) > 1 else np.array([])
    return len(cmds), step
rows = []
for r in d.itertuples():
    s = r.completion
    if r.truncated:
        n, st = last_path(s) and stats(last_path(s)) or (0, np.array([]))
        tail = st[-300:]
        rows.append(dict(cfg=r.cfg_id, trunc=True, cmds_last_path=n, tail_mean_step=tail.mean() if len(tail) else np.nan,
                         tail_zero_frac=(tail < 0.05).mean() if len(tail) else np.nan, n_paths=s.count("<path"), n_tok=r.n_tokens))
    else:
        ps = re.findall(r' d="([^"]*)"', s); ns = [stats(p)[0] for p in ps] or [0]
        rows.append(dict(cfg=r.cfg_id, trunc=False, cmds_last_path=max(ns), n_paths=len(ps), n_tok=r.n_tokens))
R = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(R.groupby(["cfg", "trunc"]).agg(n=("n_tok", "size"), cmds_median=("cmds_last_path", "median"), cmds_max_med=("cmds_last_path", "max"),
      n_paths=("n_paths", "median"), step=("tail_mean_step", "median"), zero=("tail_zero_frac", "median")).round(2))
# training data reference
t = pd.read_parquet("data/sft_cs/all50k_clean.parquet").sample(4000, random_state=0)
mx, tot = [], []
for s in t.svg:
    ps = re.findall(r' d="([^"]*)"', s); ns = [len(CMD.findall(p)) for p in ps] or [0]; mx.append(max(ns)); tot.append(len(ps))
mx = np.array(mx); tot = np.array(tot)
print("\nTRAIN longest path in cmds: quantiles", np.quantile(mx, [.5, .9, .99, .999]).round(0), " frac svgs with a path >500 cmds:", (mx > 500).mean().round(3), ">1000:", (mx > 1000).mean().round(3))
print("TRAIN n paths per svg quantiles", np.quantile(tot, [.5, .9, .99]).round(0))
