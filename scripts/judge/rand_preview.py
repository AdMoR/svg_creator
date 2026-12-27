import io, random
import pandas as pd
from PIL import Image, ImageDraw
from svg_drawer.judge.noise import add_rand
from svg_drawer.common.seeds.render import render_png
if __name__ == "__main__":
    d = pd.read_parquet("data/sft_cs/all50k_clean.parquet").sample(6, random_state=5).svg.tolist()
    rng = random.Random(1); S = 200; kinds = ["poly", "bezier", "mixed", "scribble", "scramble"]
    sh = Image.new("RGB", (S * 6, S * 11), "white"); dr = ImageDraw.Draw(sh)
    for j, svg in enumerate(d):
        sh.paste(Image.open(io.BytesIO(render_png(svg, 192))).convert("RGB"), (j * S, 0))
        for r, k in enumerate(kinds):
            for q, base in enumerate((None, svg)):                      # pure random picture, then overlay/corruption of the real one
                s, m = add_rand(base, rng, k); sh.paste(Image.open(io.BytesIO(render_png(s, 192))).convert("RGB"), (j * S, (1 + 2 * r + q) * S))
                if j == 0: dr.text((4, (1 + 2 * r + q) * S + 2), f"{k} {'pure' if base is None else 'on real'} n={m['n']}", fill="red")
    sh.save("data/hr/plots/rand_preview.png")
