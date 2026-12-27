"""Best-of-N ranking for one prompt with the negative-rubric score. usage: hr_rank_sheet.py <eval_dir> <seed_id>"""
import sys, textwrap
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
E = f"data/hr/eval/{sys.argv[1]}"; sid = sys.argv[2]
r = pd.read_parquet(f"{E}/scored_neg.parquet").reset_index(drop=True); ds = pd.read_parquet("data/hr/dataset.parquet").set_index("seed_id")
g = r[r.seed_id == sid].sort_values(["score_neg", "score"], ascending=False)
F = ImageFont.load_default(size=14); S = 230; C = 5; head = textwrap.wrap(f"{sys.argv[1]} | PROMPT: " + ds.loc[sid, "instruction"], 150)
sheet = Image.new("RGB", (S * C, 24 * len(head) + 12 + (S + 38) * 5), "white"); d = ImageDraw.Draw(sheet)
for i, l in enumerate(head): d.text((8, 6 + 18 * i), l, fill="black", font=F)
y0 = 24 * len(head) + 12
for j, (i, row) in enumerate(g.iterrows()):
    x, y = (j % C) * S, y0 + (j // C) * (S + 38)
    try: im = Image.open(f"{E}/renders/{i}.png").convert("RGB").resize((S - 8, S - 8))
    except Exception: im = Image.new("RGB", (S - 8, S - 8), "#f6b")
    sheet.paste(im, (x + 4, y))
    flags = ("CHAOS " if row.neg_chaos else "") + ("SPECKLE" if row.neg_speckle else "") + ("INVALID" if not row.r0 else "")
    d.text((x + 6, y + S - 6), f"#{j+1} new {row.score_neg:.2f} (old {row.score:.2f})", fill="#0a0" if row.score_neg >= .3 else "black", font=F)
    d.text((x + 6, y + S + 10), flags or "clean", fill="#c00" if flags else "#777", font=F)
out = f"data/hr/plots/rank_{sys.argv[1]}_{sid}.png"; sheet.save(out)
print(out, "new:", g.score_neg.round(2).tolist()[:8], "| old-best rank:", int(list(g.index).index(g.score.idxmax())) + 1)
