"""Effect of 1-decimal rounding on ColorSVG: pixel difference and collapsed (zero-length) path segments, raw vs rounded."""
import json, re
import numpy as np
from svg_drawer.common.config import load_config
from svg_drawer.common.seeds.normalize import normalize_svg, round_numbers, ROUND_ATTRS
from svg_drawer.common.seeds.render import Renderer, png_to_array

AT = re.compile(r'(\s(?:%s))="([^"]*)"' % "|".join(sorted(ROUND_ATTRS, key=len, reverse=True)))
N = {"M": 2, "L": 2, "C": 6, "A": 7, "Z": 0}

def degenerate(svg):
    z = tot = 0
    for d in re.findall(r'\sd="([^"]*)"', svg):
        cur = start = None
        for c, args in re.findall(r"([MLCAZmlcaz])([^MLCAZmlcaz]*)", d):
            v = [float(t) for t in re.findall(r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", args)]
            if c == "Z": cur = start; continue
            for i in range(0, len(v), N[c]):
                a = v[i:i + N[c]]; end = tuple(a[-2:])
                if c == "M": cur = start = end; continue
                pts = [tuple(a[j:j + 2]) for j in range(0, 6, 2)] if c == "C" else [end]
                tot += 1; z += all(p == cur for p in pts); cur = end
    return z, tot

if __name__ == "__main__":
    cfg = load_config(); raw = json.load(open("ColorSVG-100K/train.json"))
    idx = np.random.default_rng(0).choice(len(raw), 2000, replace=False)
    a = [normalize_svg(raw[i]["svg"]) for i in idx]
    b = [AT.sub(lambda m: f'{m.group(1)}="{round_numbers(m.group(2))}"', s) for s in a]
    # normalize_svg itself must not round for the "raw" side
    a = [raw[i]["svg"] for i in idx]
    for name, s in (("raw", a), ("rounded", b)):
        z, t = map(sum, zip(*map(degenerate, s))); print(f"{name:8s} zero-length segments {z}/{t} = {100 * z / t:.3f}%")
    r = Renderer(6, cfg["render"]["size"], cfg["render"]["background"], cfg["render"]["timeout_s"])
    pa, pb = r.render_many(a), r.render_many(b); r.close()
    m = []; frac = []
    for x, y in zip(pa, pb):
        if x is None or y is None: continue
        d = np.abs(png_to_array(x).astype(float) - png_to_array(y).astype(float))
        d = d.max(-1) if d.ndim == 3 else d
        m.append(d.mean()); frac.append((d > 32).mean())
    print("size", cfg["render"]["size"], "compared", len(m))
    for n, v in (("mean abs pixel diff (0-255)", m), ("fraction of pixels differing >32", frac)):
        print(n, {q: round(float(np.percentile(v, q)), 5) for q in (50, 90, 99, 100)})
