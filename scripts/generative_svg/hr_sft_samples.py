"""10 random SFT training samples (cleaned data): full prompt + rendered SVG, grid. usage: hr_sft_samples.py"""
import io, textwrap
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from svg_drawer.common.seeds.render import render_png
from svg_drawer.generative_svg.sft.train import load_prompt

sysp = load_prompt("svg.policy")
d = pd.read_parquet("data/sft_cs/all50k_clean.parquet").sample(10, random_state=1).reset_index(drop=True)
F = ImageFont.load_default(size=13); FB = ImageFont.load_default(size=15)
W, IMG, COLS = 460, 400, 5
sysw = textwrap.wrap("SYSTEM: " + sysp.replace("\n", " "), 230)
cells = []
for r in d.itertuples():
    png = render_png(r.svg, size=IMG)
    im = Image.open(io.BytesIO(png)).convert("RGB") if png else Image.new("RGB", (IMG, IMG), "pink")
    cells.append((r, im))
CH = IMG + 190
head = 16 * len(sysw) + 20
sheet = Image.new("RGB", (W * COLS, head + CH * 2), "white"); dr = ImageDraw.Draw(sheet)
for i, l in enumerate(sysw): dr.text((10, 8 + 16 * i), l, fill="black", font=F)
for k, (r, im) in enumerate(cells):
    x, y = (k % COLS) * W, head + (k // COLS) * CH
    sheet.paste(im, (x + (W - IMG) // 2, y)); dr.rectangle([x + (W - IMG) // 2, y, x + (W + IMG) // 2, y + IMG], outline="#999")
    t = [f"{r.seed_id}  |  {r.svg_tokens} svg tokens", "USER:"] + textwrap.wrap(r.description, 58)
    for i, l in enumerate(t[:11]): dr.text((x + 14, y + IMG + 8 + 15 * i), l, fill="#222" if i else "#06c", font=F)
sheet.save("data/hr/plots/sft_samples.png"); print(sheet.size, d.seed_id.tolist())
