import re, numpy as np, pandas as pd
t = pd.read_parquet("data/sft_cs/all50k_clean.parquet").sample(6000, random_state=0)
CMD = re.compile(r"[MLCAZ][^MLCAZ]*")
def rep(s, minp=8, maxp=300, k=3):
    # does s contain a unit repeated >=k times consecutively (checked on command tokens)
    c = CMD.findall(s)
    for p in range(1, 40):
        run = 0
        for i in range(len(c) - p):
            run = run + 1 if c[i] == c[i + p] else 0
            if run >= p * (k - 1) and p * k >= 6: return p, c[i - run + 1: i - run + 1 + p]
    return None
n = hit = 0; ex = []; longp = 0; fine = 0; npath = 0
for s in t.svg:
    for d in re.findall(r' d="([^"]*)"', s):
        npath += 1; c = CMD.findall(d)
        if len(c) >= 100: longp += 1
        r = rep(d) if len(c) >= 6 else None
        if r: hit += 1; ex.append((r[0], " ".join(r[1])[:90]))
print("paths", npath, "with >=100 cmds", longp, "with a unit repeated >=3x:", hit)
for e in ex[:10]: print(e)
