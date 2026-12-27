"""Compact ColorSVG format: <path fill d> only, coordinates in 0-1 with 4 decimals (no leading zero), empty segments removed.
convert(raw_svg) -> body (model target); wrap(body) -> renderable SVG. Run as a script to verify on 2000 raw SVGs."""
import json
import re

import numpy as np

NUM = re.compile(r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
NARGS = {"M": 2, "L": 2, "C": 6, "A": 7}
HEAD = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1" width="200px" height="200px">'


def fmt(v: float) -> str:  # input on the 0-100 canvas
    t = re.sub(r"^(-?)0\.", r"\1.", f"{v / 100:.4f}".rstrip("0").rstrip("."))
    return "0" if t in ("-0", "") else t


def clean_path(d: str) -> str:
    """Round, then drop segments that draw nothing (every point equals the current point; arc ending where it starts)."""
    if re.search(r"(?![MLCAZ])[A-DF-Za-df-z]", d):
        raise ValueError("unsupported path command")
    segs, cur, start = [], None, None
    for c, args in re.findall(r"([MLCAZ])([^MLCAZ]*)", d):
        if c == "Z":
            segs.append(("Z", [])); cur = start; continue
        toks = NUM.findall(args); n = NARGS[c]
        if not toks or len(toks) % n:
            raise ValueError("bad argument count")
        for i in range(0, len(toks), n):
            a = [str(int(float(t))) if c == "A" and j in (2, 3, 4) else fmt(float(t)) for j, t in enumerate(toks[i:i + n])]  # rotation/flags unscaled
            cmd = "L" if c == "M" and i else c  # extra pairs after M are implicit line-tos
            end = tuple(a[-2:])
            if cmd == "M":
                cur = start = end
            else:
                pts = [tuple(a[j:j + 2]) for j in (0, 2, 4)] if cmd == "C" else [end]
                if all(p == cur for p in pts):
                    continue
                cur = end
            segs.append((cmd, a))
    # drop subpaths that no longer draw anything ("M", "M Z"), only when nothing continues from them
    out, i = [], 0
    while i < len(segs):
        j = i + 1
        while j < len(segs) and segs[j][0] != "M":
            j += 1
        sub = segs[i:j]
        if any(c not in "MZ" for c, _ in sub):
            out += sub
        i = j
    return " ".join(c + " ".join(a) for c, a in out)


def convert(svg: str) -> str:
    paths = re.findall(r'<path fill="([^"]*)"[^>]*?\sd="([^"]*)"', svg)
    if len(paths) != len(re.findall(r"<(?!/|svg\b|\?|!)", svg)):
        raise ValueError("unexpected element")
    return "".join(f'<path fill="{f}" d="{c}"/>' for f, d in paths if (c := clean_path(d)))


def wrap(body: str) -> str:
    return f"{HEAD}{body}</svg>"


if __name__ == "__main__":
    from transformers import AutoTokenizer

    from hr_precision import F, body as uncleaned
    from hr_roundcheck import degenerate
    from svg_drawer.common.config import load_config
    from svg_drawer.common.seeds.render import Renderer, png_to_array

    cfg = load_config(); tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    raw = json.load(open("ColorSVG-100K/train.json")); a = [raw[i]["svg"] for i in np.random.default_rng(0).choice(len(raw), 2000, replace=False)]
    old = [uncleaned(s, F[".xxxx (1e-4)"][0]) for s in a]; new = [convert(s) for s in a]
    r = Renderer(6, cfg["render"]["size"], cfg["render"]["background"], cfg["render"]["timeout_s"])
    pr, po, pn = r.render_many(a), r.render_many([wrap(b) for b in old]), r.render_many([wrap(b) for b in new]); r.close()
    for name, ref in (("cleaned vs uncleaned 1e-4", po), ("cleaned vs raw", pr)):
        m, mx = [], []
        for x, y in zip(ref, pn):  # one pair at a time: keeping all decoded images does not fit in RAM
            if x is None or y is None: continue
            d = np.abs(png_to_array(x).astype(np.int16) - png_to_array(y).astype(np.int16)); m.append(d.mean()); mx.append(d.max())
        print(f"{name}: compared {len(m)} identical {sum(v == 0 for v in mx)} mean-diff median {np.median(m):.4f} max {max(m):.3f} largest pixel diff {max(mx)}", flush=True)
    for name, b in (("uncleaned", old), ("cleaned", new)):
        z, t = map(sum, zip(*map(degenerate, b))); n = [len(i) for i in tok(b, add_special_tokens=False)["input_ids"]]
        print(f"{name:10s} empty {z}/{t}  mean tokens {np.mean(n):.0f}  p99 {np.percentile(n, 99):.0f}")
