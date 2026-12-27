"""Synthetic particle-noise overlays for SVGs (negative-rubric training data for the judge)."""
from __future__ import annotations

import math
import random

NEG_STATEMENTS = {
    "speckle": "The image contains scattered small specks, dots or particles of random noise that are not part of the described subject.",
}
KINDS = ("dots", "dust", "clustered", "confetti", "saltpepper", "streaks")


def _col(rng: random.Random, mode: str) -> str:
    if mode == "gray":
        g = rng.randint(0, 200); return f"#{g:02x}{g:02x}{g:02x}"
    if mode == "dark":
        return f"#{rng.randint(0, 60):02x}{rng.randint(0, 60):02x}{rng.randint(0, 60):02x}"
    return f"#{rng.randint(0, 255):02x}{rng.randint(0, 255):02x}{rng.randint(0, 255):02x}"


def noise_elements(rng: random.Random, kind: str, n: int) -> str:
    """SVG fragment (viewBox 0 0 100 100) with n noise particles."""
    cmode = rng.choice(["rand", "rand", "gray", "dark"])
    els = []
    centers = [(rng.uniform(10, 90), rng.uniform(10, 90), rng.uniform(5, 18)) for _ in range(rng.randint(2, 6))]
    for _ in range(n):
        x, y = rng.uniform(0, 100), rng.uniform(0, 100)
        if kind == "clustered":
            cx, cy, s = rng.choice(centers); x, y = rng.gauss(cx, s), rng.gauss(cy, s)
        c = _col(rng, cmode); op = rng.choice([1.0, 1.0, 0.8, 0.6])
        if kind in ("dots", "clustered"):
            els.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rng.uniform(0.5, 2.2):.1f}" fill="{c}" fill-opacity="{op}"/>')
        elif kind == "dust":
            els.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rng.uniform(0.3, 0.9):.1f}" fill="{c}"/>')
        elif kind == "saltpepper":
            s = rng.uniform(0.6, 1.6); c = rng.choice(["#000000", "#333333", "#888888", "#ffffff"])
            els.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{s:.1f}" height="{s:.1f}" fill="{c}"/>')
        elif kind == "confetti":
            s, a = rng.uniform(1.0, 3.0), rng.uniform(0, 360)
            els.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{s:.1f}" height="{s/2:.1f}" fill="{c}" transform="rotate({a:.0f} {x:.1f} {y:.1f})"/>')
        else:  # streaks: tiny random line segments
            a, l = rng.uniform(0, 2 * math.pi), rng.uniform(1, 4)
            els.append(f'<path d="M{x:.1f} {y:.1f} L{x + l * math.cos(a):.1f} {y + l * math.sin(a):.1f}" stroke="{c}" stroke-width="{rng.uniform(0.3, 0.9):.1f}" fill="none"/>')
    return "".join(els)


def add_noise(svg: str, rng: random.Random, kind: str | None = None, n: int | None = None) -> tuple[str, dict]:
    kind = kind or rng.choice(KINDS)
    n = n or int(math.exp(rng.uniform(math.log(30), math.log(500))))
    i = svg.rfind("</svg>")
    if i < 0: return svg, {}
    return svg[:i] + noise_elements(rng, kind, n) + svg[i:], {"kind": kind, "n": n}


def blank_noise(rng: random.Random, kind: str | None = None, n: int | None = None) -> tuple[str, dict]:
    return add_noise('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" height="200px" width="200px"></svg>', rng, kind, n)


# ---- random-path noise: random shapes/fills with random numbers in the viewport (chaotic "model-failure" look) ----
NEG_STATEMENTS["chaos"] = "The image consists of random chaotic overlapping shapes and fragments that do not form a coherent, recognisable object."
RAND_KINDS = ("poly", "bezier", "mixed", "scribble", "scramble")     # `scramble` = real SVG with coordinates corrupted; `scribble` is held out of judge training


def _rand_path(rng: random.Random, kind: str, big: bool) -> str:
    sc = rng.choice([100, 60, 30, 15]) if big else rng.choice([30, 15, 8])
    cx, cy = rng.uniform(0, 100), rng.uniform(0, 100)
    pt = lambda: f"{min(100, max(0, cx + rng.uniform(-sc, sc))):.1f} {min(100, max(0, cy + rng.uniform(-sc, sc))):.1f}"
    if kind == "poly":
        return "M" + " L".join(pt() for _ in range(rng.randint(3, 9))) + " Z"
    if kind == "bezier":
        return f"M{pt()} " + " ".join(f"C{pt()} {pt()} {pt()}" for _ in range(rng.randint(2, 6))) + " Z"
    d = f"M{pt()}"                                       # mixed
    for _ in range(rng.randint(3, 10)):
        d += rng.choice([f" L{pt()}", f" C{pt()} {pt()} {pt()}", f" L{pt()}"])
    return d + " Z"


def rand_shapes(rng: random.Random, kind: str, k: int) -> str:
    out = []
    for _ in range(k):
        c = f"#{rng.randint(0, 255):02x}{rng.randint(0, 255):02x}{rng.randint(0, 255):02x}"
        if kind == "scribble":
            d = f"M{rng.uniform(0, 100):.1f} {rng.uniform(0, 100):.1f} " + " ".join(f"L{rng.uniform(0, 100):.1f} {rng.uniform(0, 100):.1f}" for _ in range(rng.randint(3, 12)))
            out.append(f'<path fill="none" stroke="{c}" stroke-width="{rng.uniform(0.5, 4):.1f}" d="{d}"/>')
        else:
            op = rng.choice([1.0, 1.0, 1.0, 0.7])
            out.append(f'<path fill="{c}" fill-opacity="{op}" filling="0" d="{_rand_path(rng, kind, big=rng.random() < 0.5)}"/>')
    return "".join(out)


def scramble(svg: str, rng: random.Random, sigma: float) -> str:
    """Keep the real SVG's colours/structure but corrupt geometry: every number in a path d gets gaussian noise (clamped to 0-100)."""
    import re
    def fix(m):
        return 'd="' + re.sub(r"-?\d+\.?\d*", lambda n: f"{min(100.0, max(0.0, float(n.group()) + rng.gauss(0, sigma))):.1f}" if True else n.group(), m.group(1)) + '"'
    return re.sub(r' d="([^"]*)"', lambda m: " " + fix(m), svg)


def add_rand(svg: str | None, rng: random.Random, kind: str | None = None) -> tuple[str, dict]:
    """svg=None -> pure random picture on white; else random shapes overlaid on (or, for `scramble`, corrupting) the real SVG."""
    kind = kind or rng.choice(RAND_KINDS)
    head = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" height="200px" width="200px">'
    if kind == "scramble":
        if svg is None: kind = "poly"
        else:
            sg = rng.uniform(8, 35); return scramble(svg, rng, sg), {"kind": kind, "n": round(sg, 1)}
    k = rng.randint(8, 60) if svg is None else rng.randint(4, 30)
    frag = rand_shapes(rng, kind, k)
    if svg is None: return head + frag + "</svg>", {"kind": kind, "n": k}
    i = svg.rfind("</svg>"); return svg[:i] + frag + svg[i:], {"kind": kind, "n": k}


# ---- "few random shapes": nothing recognisable, only a handful of random paths (scattered, clustered or chained) ----
NEG_STATEMENTS["unrecognisable"] = ("The image does not look like any recognisable object, person, animal, scene or composition; "
                                    "it is only a few random abstract shapes.")
FEW_KINDS = ("poly", "bezier", "mixed")      # `bezier` is held out of judge training (test only)
FEW_LAYOUTS = ("scatter", "cluster", "chain")


def _blob(rng: random.Random, kind: str, cx: float, cy: float, s: float) -> str:
    cl = lambda v: min(100.0, max(0.0, v))
    if kind == "poly":
        n = rng.randint(5, 8); a0 = rng.uniform(0, 6.28)
        pts = [(cl(cx + s * rng.uniform(0.35, 1.0) * math.cos(a0 + 6.28 * i / n + rng.uniform(-.25, .25))), cl(cy + s * rng.uniform(0.35, 1.0) * math.sin(a0 + 6.28 * i / n + rng.uniform(-.25, .25)))) for i in range(n)]
        return "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts) + " Z"
    pt = lambda: f"{cl(cx + rng.uniform(-1.3, 1.3) * s):.1f} {cl(cy + rng.uniform(-1.3, 1.3) * s):.1f}"
    if kind == "bezier":
        return f"M{pt()} " + " ".join(f"C{pt()} {pt()} {pt()}" for _ in range(rng.randint(3, 5))) + " Z"
    d = f"M{pt()}"                                  # mixed
    for _ in range(rng.randint(4, 7)): d += rng.choice([f" L{pt()}", f" C{pt()} {pt()} {pt()}"])
    return d + " Z"


def few_random(rng: random.Random, kind: str | None = None, layout: str | None = None) -> tuple[str, dict]:
    kind = kind or rng.choice(FEW_KINDS); layout = layout or rng.choice(FEW_LAYOUTS); k = rng.randint(2, 7)
    cm = rng.choice(["same", "palette", "random"]); base = f"#{rng.randint(0, 255):02x}{rng.randint(0, 255):02x}{rng.randint(0, 255):02x}"
    pal = [f"#{rng.randint(0, 255):02x}{rng.randint(0, 255):02x}{rng.randint(0, 255):02x}" for _ in range(rng.randint(2, 3))]
    cx0, cy0 = rng.uniform(25, 75), rng.uniform(25, 75); px, py = cx0, cy0; els = []
    for _ in range(k):
        if layout == "scatter": cx, cy, s = rng.uniform(10, 90), rng.uniform(10, 90), rng.uniform(8, 30)
        elif layout == "cluster": cx, cy, s = rng.gauss(cx0, 9), rng.gauss(cy0, 9), rng.uniform(8, 22)
        else:                                                     # chain: each shape next to the previous one
            s = rng.uniform(8, 20); a = rng.uniform(0, 6.28); cx, cy = px + 1.2 * s * math.cos(a), py + 1.2 * s * math.sin(a); px, py = cx, cy
        c = base if cm == "same" else (rng.choice(pal) if cm == "palette" else f"#{rng.randint(0, 255):02x}{rng.randint(0, 255):02x}{rng.randint(0, 255):02x}")
        els.append(f'<path fill="{c}" fill-opacity="1.0" filling="0" d="{_blob(rng, kind, cx, cy, s)}"/>')
    head = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" height="200px" width="200px">'
    return head + "".join(els) + "</svg>", {"kind": kind, "layout": layout, "n": k, "colors": cm}
