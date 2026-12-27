import json, glob
import pandas as pd
import os; M = pd.concat([pd.read_parquet(f) for f in ("data/adaptive/meta.parquet", "data/adaptive/meta_hi.parquet") if os.path.exists(f)]).set_index("id"); rows = []; bad = []
for f in sorted(glob.glob("data/adaptive/out/t*.jsonl")):
    b = json.load(open(f.replace("/out/", "/batches/").replace(".jsonl", ".json"))); ids = [x["id"] for x in b["items"]]
    r = [json.loads(l) for l in open(f) if l.strip()]; ok = sorted(x["id"] for x in r) == sorted(ids) and all(x["tier"] in (0, 1, 2, 3) for x in r)
    if not ok: bad.append(f)
    rows += r
G = pd.DataFrame(rows).drop_duplicates("id").set_index("id").join(M[["subject", "src_id", "degraded", "how", "severity", "tok", "npath"]])
print(len(G), "graded; bad files:", bad); print(G.groupby("degraded").tier.value_counts(normalize=True).unstack().round(2))
print(G.groupby("how").tier.mean().round(2).to_dict()); print("real icons: mean tokens by tier\n", G[~G.degraded].groupby("tier")[["tok", "npath"]].mean().round(0))
G.to_parquet("data/adaptive/grades.parquet")
