import io, random
import pandas as pd
from PIL import Image, ImageDraw
from svg_drawer.judge.noise import add_noise, KINDS
from svg_drawer.common.seeds.render import render_png
if __name__ == "__main__":
    d = pd.read_parquet("data/sft_cs/all50k_clean.parquet").sample(6, random_state=5).svg.tolist()
    rng = random.Random(0); S = 200; sh = Image.new("RGB", (S * 6, S * 7), "white"); dr = ImageDraw.Draw(sh)
    for j, svg in enumerate(d):
        sh.paste(Image.open(io.BytesIO(render_png(svg, 192))).convert("RGB"), (j * S, 0))
        for r, (k, n) in enumerate([("dots", 40), ("dust", 300), ("clustered", 120), ("confetti", 80), ("saltpepper", 400), ("streaks", 150)]):
            s, m = add_noise(svg, rng, k, n); sh.paste(Image.open(io.BytesIO(render_png(s, 192))).convert("RGB"), (j * S, (r + 1) * S))
            if j == 0: dr.text((4, (r + 1) * S + 2), f"{k} n={n}", fill="red")
    sh.save("data/hr/plots/noise_preview.png")
