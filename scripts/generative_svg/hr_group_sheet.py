"""usage: hr_group_sheet.py <eval_dir> <seed_id>  -> 25-sample sheet for one prompt"""
import sys, textwrap
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
E = f"data/hr/eval/{sys.argv[1]}"; sid = sys.argv[2]
r = pd.read_parquet(f"{E}/scored.parquet").reset_index(drop=True); ds = pd.read_parquet("data/hr/dataset.parquet").set_index("seed_id")
g = r[r.seed_id == sid].sort_values("score", ascending=False)
F = ImageFont.load_default(size=14); S = 230; C = 5
head = textwrap.wrap("PROMPT: " + ds.loc[sid, "instruction"], 150)
sheet = Image.new("RGB", (S * C, 24 * len(head) + 12 + (S + 22) * 5), "white"); d = ImageDraw.Draw(sheet)
for i, l in enumerate(head): d.text((8, 6 + 18 * i), l, fill="black", font=F)
y0 = 24 * len(head) + 12
for j, (i, row) in enumerate(g.iterrows()):
    x, y = (j % C) * S, y0 + (j // C) * (S + 22)
    try: im = Image.open(f"{E}/renders/{i}.png").convert("RGB").resize((S - 8, S - 8))
    except Exception: im = Image.new("RGB", (S - 8, S - 8), "#f6b")
    sheet.paste(im, (x + 4, y)); col = "#0a0" if row.score >= .5 else "black"
    d.text((x + 6, y + S - 6), f"#{j+1}  score {row.score:.2f}  {'TRUNC' if row.truncated else ''}", fill=col, font=F)
out = f"data/hr/plots/group_{sys.argv[1]}_{sid}.png"; sheet.save(out); print(out, g.score.round(2).tolist())
