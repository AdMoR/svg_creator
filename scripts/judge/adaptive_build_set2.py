"""Enrichment for the tier-3 class: 25 more REAL icons per subject from the top complexity band (disjoint from set 1) -> batches t0100.. ; meta in data/adaptive/meta_hi.parquet"""
import json
from pathlib import Path
import pandas as pd
from svg_drawer.common.seeds.render import Renderer
from adaptive_build_set import SUBJ, HEADS
if __name__ == "__main__":
    out = Path("data/adaptive"); used = set(pd.read_parquet(out / "meta.parquet").src_id)
    d = pd.read_parquet(HEADS); d = d[~d.svg_also_in_50k & ~d.repeat_within_38k & ~d.seed_id.isin(used)].copy(); d["tok"] = d.svg_tokens.astype(int); d = d[d.tok < 12000]
    rows = []
    for sj in SUBJ:
        g = d[d["head"] == sj].sort_values("tok"); g = g.iloc[int(len(g) * 0.6):]; g = g.sample(min(25, len(g)), random_state=7)
        base = len(rows)
        rows += [dict(id=f"ah{base + j:05d}", subject=sj, src_id=r.seed_id, svg=r.svg, degraded=False, how="none", severity=0.0, tok=int(r.tok), npath=r.svg.count("<path"), caption=r.description) for j, r in enumerate(g.itertuples())]
    M = pd.DataFrame(rows).sample(frac=1, random_state=2).reset_index(drop=True); rend = Renderer(8, 384, "#ffffff", 4.0)
    for k in range(0, len(M), 400):
        ch = M.iloc[k:k + 400]
        for i, png in zip(ch.id, rend.render_many(ch.svg.tolist())):
            if png: (out / "png" / f"{i}.png").write_bytes(png)
    rend.close(); M = M[M.id.map(lambda i: (out / "png" / f"{i}.png").exists())].reset_index(drop=True); M.to_parquet(out / "meta_hi.parquet")
    for b in range(0, len(M), 24):
        json.dump({"items": [dict(id=r.id, subject=r.subject, png=str((out / "png" / f"{r.id}.png").resolve())) for r in M.iloc[b:b + 24].itertuples()]}, open(out / "batches" / f"t{100 + b // 24:04d}.json", "w"))
    print(len(M), "images;", (len(M) + 23) // 24, "batches t0100..")
