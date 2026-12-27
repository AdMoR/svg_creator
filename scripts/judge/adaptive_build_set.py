"""Build the tier-grading set: for 24 subjects, real ColorSVG icons stratified by complexity + degraded copies (path dropping / coordinate scrambling).
Grader (Haiku subagent) sees only the PNG and the subject; degradation info stays in meta.parquet. Output: data/adaptive/{png,batches,meta.parquet}"""
import json, random, re
from pathlib import Path
import numpy as np, pandas as pd
from svg_drawer.judge.noise import scramble
from svg_drawer.common.seeds.render import Renderer

SUBJ = ["bottle", "cup", "cupcake", "tree", "hat", "house", "truck", "rocket", "bus", "sneaker", "apple", "flower", "car", "book", "bell", "bag", "backpack", "airplane", "mug", "cake", "jar", "bucket", "snowman", "cloud"]
HEADS = "/tmp/claude-1000/-media-amor-data-code-dw-svg-drawer/9a11b17d-921d-4ae2-8beb-d013d02685b0/scratchpad/heads.parquet"
N_REAL, N_DEG, BATCH = 28, 14, 24

def drop_paths(svg, rng, frac):
    paths = list(re.finditer(r"<path\b[^>]*?/>", svg)); k = int(round(len(paths) * frac))
    if len(paths) < 3 or k < 1: return svg
    kill = sorted(rng.sample(range(len(paths)), min(k, len(paths) - 1)), reverse=True)
    for i in kill: svg = svg[:paths[i].start()] + svg[paths[i].end():]
    return svg

def main():
    out = Path("data/adaptive"); (out / "png").mkdir(parents=True, exist_ok=True); (out / "batches").mkdir(exist_ok=True); (out / "out").mkdir(exist_ok=True)
    d = pd.read_parquet(HEADS); d = d[~d.svg_also_in_50k & ~d.repeat_within_38k].copy(); d["tok"] = d.svg_tokens.astype(int); d = d[d.tok < 12000]
    rng = random.Random(5); rows = []
    for sj in SUBJ:
        g = d[d["head"] == sj].sort_values("tok").reset_index(drop=True)
        assert len(g) >= N_REAL + N_DEG, (sj, len(g))
        idx = np.linspace(0, len(g) - 1, N_REAL + N_DEG).astype(int); order = list(range(N_REAL + N_DEG)); rng.shuffle(order)
        for j, o in enumerate(order):
            r = g.iloc[idx[o]]; deg = j >= N_REAL; svg, how, sev = r.svg, "none", 0.0
            if deg:
                kind = rng.choice(["drop", "scramble", "both"])
                if kind in ("drop", "both"): sev_d = rng.uniform(0.3, 0.85); svg = drop_paths(svg, rng, sev_d)
                if kind in ("scramble", "both"): sev_s = rng.choice([1.5, 3, 6, 10]); svg = scramble(svg, rng, sev_s)
                how = kind; sev = round({"drop": sev_d if kind == "drop" else 0, "scramble": sev_s if kind == "scramble" else 0}.get(kind, 0) or (sev_d if kind == "both" else 0), 2)
            rows.append(dict(id=f"ad{len(rows):05d}", subject=sj, src_id=r.seed_id, svg=svg, degraded=deg, how=how, severity=sev, tok=int(r.tok), npath=r.svg.count("<path"), caption=r.description))
    M = pd.DataFrame(rows); M = M.sample(frac=1, random_state=1).reset_index(drop=True)             # shuffle so batches mix subjects/degradation
    rend = Renderer(8, 384, "#ffffff", 4.0)
    for k in range(0, len(M), 400):
        ch = M.iloc[k:k + 400]; pngs = rend.render_many(ch.svg.tolist())
        for i, png in zip(ch.id, pngs):
            if png: (out / "png" / f"{i}.png").write_bytes(png)
    rend.close(); M = M[M.id.map(lambda i: (out / "png" / f"{i}.png").exists())].reset_index(drop=True)
    M.to_parquet(out / "meta.parquet")
    for b in range(0, len(M), BATCH):
        items = [dict(id=r.id, subject=r.subject, png=str((out / "png" / f"{r.id}.png").resolve())) for r in M.iloc[b:b + BATCH].itertuples()]
        json.dump({"items": items}, open(out / "batches" / f"t{b // BATCH:04d}.json", "w"))
    print(len(M), "images;", len(list((out / "batches").glob("*.json"))), "batches; degraded", int(M.degraded.sum()))

if __name__ == "__main__":
    main()
