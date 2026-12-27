"""Grade the benchmark images with one judge -> data/judge_cmp/grades/<split>_<judge>.parquet (image_id,item_idx,p).
judges: v8 | item_base | item_var | item_con | list_img | list_code | listzs_img | listzs_code (list format, v8 adapter, untrained) | q4_desc | q4_direct
usage: cmp_grade.py <judge> <split>"""
import sys, json
import numpy as np, pandas as pd
from svg_drawer.judge.compare.common import *

judge, split = sys.argv[1], sys.argv[2]
I = pd.read_parquet(CMP / f"images_{split}.parquet"); L = pd.read_parquet(CMP / f"labels_{split}.parquet")
out = CMP / "grades" / f"{split}_{judge}.parquet"; rows = []

if judge in ("v8", "item_base", "item_var", "item_con"):
    from svg_drawer.judge.pointwise.infer import Judge
    ad = ROOT / "data/checkpoints" / ("judge_v8" if judge == "v8" else f"cmp_judge_{judge}")
    J = Judge(adapter=str(ad), batch_size=16)
    pn = dict(zip(I.image_id, I.png))
    p = J.p_yes([open(pn[i], "rb").read() for i in L.image_id], L.statement.tolist())
    rows = pd.DataFrame({"image_id": L.image_id, "item_idx": L.item_idx, "p": p})
elif judge.startswith("list") or judge.startswith("listzs"):
    from svg_drawer.judge.compare.listjudge import ListJudge
    zs = judge.startswith("listzs"); code = judge.endswith("code")
    ad = ROOT / "data/checkpoints" / ("judge_v8" if zs else f"cmp_judge_{judge}")
    J = ListJudge(adapter=str(ad), with_code=code); r = []
    for iid, g in L.groupby("image_id"):
        g = g.sort_values("item_idx"); im = I[I.image_id == iid].iloc[0]
        p = J.p_yes(open(im.png, "rb").read(), list(g.statement), list(g.level), im.svg)
        r += [{"image_id": iid, "item_idx": int(k), "p": float(v)} for k, v in zip(g.item_idx, p)]
    rows = pd.DataFrame(r)
elif judge in ("q4_desc", "q4_direct"):
    f = CMP / "qwen4" / (f"match_{split}.jsonl" if judge == "q4_desc" else f"direct_{split}.jsonl")
    V = {"yes": 1.0, "partial": 0.5, "no": 0.0}; r = []
    for l in f.open():
        o = json.loads(l)
        if not isinstance(o.get("verdicts"), list): continue
        got = {int(v["idx"]): V.get(str(v.get("verdict")).lower(), np.nan) for v in o["verdicts"] if isinstance(v, dict) and "idx" in v}
        n = (L.image_id == o["key"]).sum()
        r += [{"image_id": o["key"], "item_idx": k, "p": got.get(k, 0.0)} for k in range(n)]
    rows = pd.DataFrame(r)
rows.to_parquet(out); print(judge, split, len(rows), "rows", rows.image_id.nunique(), "images", "mean p", float(rows.p.mean()))
