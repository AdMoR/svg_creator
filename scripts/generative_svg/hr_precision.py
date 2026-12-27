"""Compare coordinate formats on 2000 raw ColorSVG SVGs: pixel difference vs raw, collapsed segments, Qwen tokens."""
import json, re
import numpy as np
from hr_roundcheck import degenerate
from svg_drawer.common.config import load_config
from svg_drawer.common.seeds.render import Renderer, png_to_array

NUM = re.compile(r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

def path(d, fmt):  # rescale geometry; arc rotation and flags (args 2,3,4 of each 7) untouched
    out = []
    for c, args in re.findall(r"([MLCAZ])([^MLCAZ]*)", d):
        out.append(c + " ".join(f"{int(float(t))}" if c == "A" and i % 7 in (2, 3, 4) else fmt(float(t)) for i, t in enumerate(NUM.findall(args))))
    return " ".join(out)

def dec(n):  # 0-1 range, n decimals, no leading zero
    def f(v):
        t = re.sub(r"^(-?)0\.", r"\1.", f"{v / 100:.{n}f}".rstrip("0").rstrip("."))
        return "0" if t in ("-0", "") else t
    return f

F = {".xxx (1e-3)": (dec(3), 1), ".xxxx (1e-4)": (dec(4), 1),
     "int 0-1000": (lambda v: str(round(v * 10)), 1000), "int 0-10000": (lambda v: str(round(v * 100)), 10000)}

def body(s, f):
    return "".join(f'<path fill="{p}" d="{path(d, f)}"/>' for p, d in re.findall(r'<path fill="([^"]*)"[^>]*?\sd="([^"]*)"', s))

if __name__ == "__main__":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B"); cfg = load_config()
    raw = json.load(open("ColorSVG-100K/train.json")); idx = np.random.default_rng(0).choice(len(raw), 2000, replace=False)
    a = [raw[i]["svg"] for i in idx]
    r = Renderer(6, cfg["render"]["size"], cfg["render"]["background"], cfg["render"]["timeout_s"]); pa = r.render_many(a)
    for k, (f, side) in F.items():
        b = [body(s, f) for s in a]
        pb = r.render_many([f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {side} {side}" width="200px" height="200px">{x}</svg>' for x in b])
        diff, frac = [], []
        for x, y in zip(pa, pb):
            if x is None or y is None: continue
            d = np.abs(png_to_array(x).astype(float) - png_to_array(y).astype(float)); diff.append(d.mean())
            frac.append(((d.max(-1) if d.ndim == 3 else d) > 32).mean())
        z, t = map(sum, zip(*map(degenerate, b)))
        nt = sum(map(len, tok(b, add_special_tokens=False)["input_ids"])) / len(b)
        print(f"{k:14s} rendered {len(diff)}  empty {100 * z / t:.2f}%  tokens {nt:.0f}  pixdiff med {np.median(diff):.3f} p99 {np.percentile(diff, 99):.3f} max {max(diff):.2f}  px>32 med {100 * np.median(frac):.3f}% max {100 * max(frac):.2f}%", flush=True)
    r.close()
