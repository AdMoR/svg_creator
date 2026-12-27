"""Examples of graded recognition (resembles / precisely / many fine details) from ColorSVG: per subject, icons sorted by complexity.
Also shows the (untrained for these tiers) judge-v7 p(yes) for the three statements as a diagnostic."""
import io, sys
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from svg_drawer.common.config import load_config
from svg_drawer.judge.pointwise.infer import Judge
from svg_drawer.common.seeds.render import render_png

TIERS = ["This resembles {x}.", "This looks precisely like how {x} would typically be depicted.", "This looks like {x} with many fine details."]
SUBJ = ["cupcake", "tree", "house", "rocket", "bottle", "hat", "truck", "apple"]
SCR = "/tmp/claude-1000/-media-amor-data-code-dw-svg-drawer/9a11b17d-921d-4ae2-8beb-d013d02685b0/scratchpad/heads.parquet"

def main():
    d = pd.read_parquet(SCR); d["tok"] = d.svg_tokens.astype(int); d["npath"] = d.svg.map(lambda s: s.count("<path")); picks = []
    for sj in SUBJ:
        g = d[(d["head"] == sj) & (d.tok < 12000)].sort_values("tok").reset_index(drop=True)
        qs = [0.04, 0.22, 0.42, 0.62, 0.82, 0.985]; picks.append(g.iloc[[int(q * (len(g) - 1)) for q in qs]].assign(subject=sj, n_sub=len(g)))
    P = pd.concat(picks, ignore_index=True); art = lambda s: ("an " if s[0] in "aeiou" else "a ") + s
    J = Judge(load_config()["judge"]["model"], adapter="data/checkpoints/judge_v7", batch_size=16)
    pngs = [render_png(s, 384) for s in P.svg]
    for k, t in enumerate(TIERS): P[f"p{k+1}"] = J.p_yes(pngs, [t.format(x=art(s)) for s in P.subject])
    S = 215; C = 6; sh = Image.new("RGB", (S * C, (S + 50) * len(SUBJ)), "white"); dr = ImageDraw.Draw(sh)
    for i, r in enumerate(P.itertuples()):
        x, y = (i % C) * S, (i // C) * (S + 50); sh.paste(Image.open(io.BytesIO(pngs[i])).convert("RGB").resize((S - 6, S - 6)), (x + 3, y + 14))
        dr.text((x + 3, y + 1), f"{r.subject} #{r.n_sub} | {r.tok} tok, {r.npath} paths", fill="blue"); dr.text((x + 3, y + S + 10), f"resembles {r.p1:.2f}  precise {r.p2:.2f}  fine {r.p3:.2f}", fill="red")
        dr.text((x + 3, y + S + 24), r.description[:44], fill="#444")
    sh.save("data/hr/plots/adaptive_examples.png"); P.drop(columns="svg").to_parquet("data/hr/adaptive_examples.parquet")
    print(P.groupby(P.groupby("subject").cumcount())[["tok", "npath", "p1", "p2", "p3"]].mean().round(2))

if __name__ == "__main__":
    main()
