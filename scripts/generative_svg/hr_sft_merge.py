"""Merge all annotated SFT data: 10.2k (all.parquet) + SDK half (rest.parquet) + subagent half (sub/out/*.jsonl) -> data/sft_cs/all90k.parquet.
Columns: seed_id, description, svg, svg_tokens, source. The first 10,200 rows are the original all.parquet (keeps 1k/5k/10k nesting)."""
import json, pathlib
import pandas as pd
o = pathlib.Path("data/sft_cs")
a = pd.read_parquet(o / "all.parquet"); a["source"] = "haiku_sdk_v1"
r = pd.read_parquet(o / "rest.parquet"); r["source"] = "haiku_sdk"
c = pd.read_parquet(o / "candidates_rest.parquet", columns=["seed_id", "svg", "svg_tokens"]).iloc[40000:]
desc = {}
for f in sorted((o / "sub" / "batches").glob("b*.json")):
    ids = {x["seed_id"] for x in json.load(open(f))["items"]}
    of = o / "sub" / "out" / f.name.replace(".json", ".jsonl")
    if not of.exists(): continue
    for l in of.read_text().splitlines():
        if not l.strip(): continue
        try: x = json.loads(l)
        except Exception: continue
        if x.get("seed_id") in ids and 4 <= len(x.get("description", "").split()) <= 30 and x["seed_id"] not in desc:
            desc[x["seed_id"]] = x["description"]
s = c[c.seed_id.isin(desc)].copy(); s["description"] = s.seed_id.map(desc); s["source"] = "haiku_subagent"
cols = ["seed_id", "description", "svg", "svg_tokens", "source"]
out = pd.concat([a[cols], r[cols], s[cols]], ignore_index=True)
assert out.seed_id.is_unique
out.to_parquet(o / "all90k.parquet")
print(len(out), out.source.value_counts().to_dict(), "sub missing:", len(c) - len(s))
