import io, random
from PIL import Image, ImageDraw
from svg_drawer.judge.noise import few_random
from svg_drawer.common.seeds.render import render_png
if __name__ == "__main__":
    rng = random.Random(3); S = 200; kinds = ["poly", "bezier", "mixed"]; lay = ["scatter", "cluster", "chain"]
    sh = Image.new("RGB", (S * 9, S * 3), "white"); d = ImageDraw.Draw(sh)
    for r, k in enumerate(kinds):
        for c in range(9):
            s, m = few_random(rng, k, lay[c // 3]); sh.paste(Image.open(io.BytesIO(render_png(s, 192))).convert("RGB"), (c * S, r * S)); d.text((c * S + 3, r * S + 2), f"{k} {m['layout']} n={m['n']} {m['colors']}", fill="red")
    sh.save("data/hr/plots/few_preview.png")
