"""Visual tags of a natural SVG, from the SVG text (no rendering): number of shapes and of distinct colours, black-and-white or not.

shapes  = drawable elements, a <path> counting once per subpath (each M/m starts a visible shape)
colours = distinct fill / stroke / stop colours actually used ('none' ignored; an element without fill paints black)
grey    = a colour with max(r,g,b) - min(r,g,b) <= 24 (black, white, greys)

Bins are chosen from the histograms (scripts/dataset/1_sample_tagging/tag_samples.py --histograms) and live in BINS below.
"""
from __future__ import annotations

import re

from lxml import etree

DRAWABLE = {"path", "circle", "rect", "ellipse", "polygon", "polyline", "line", "text", "use"}
NAMED = {"black": (0, 0, 0), "white": (255, 255, 255), "red": (255, 0, 0), "green": (0, 128, 0), "blue": (0, 0, 255), "yellow": (255, 255, 0),
         "gray": (128, 128, 128), "grey": (128, 128, 128), "orange": (255, 165, 0), "purple": (128, 0, 128), "silver": (192, 192, 192),
         "navy": (0, 0, 128), "maroon": (128, 0, 0), "lime": (0, 255, 0), "aqua": (0, 255, 255), "cyan": (0, 255, 255), "fuchsia": (255, 0, 255),
         "magenta": (255, 0, 255), "teal": (0, 128, 128), "olive": (128, 128, 0), "brown": (165, 42, 42), "pink": (255, 192, 203)}
PAINT = re.compile(r"(fill|stroke|stop-color)\s*:\s*([^;\"']+)")


def parse_color(v: str):
    v = v.strip().lower()
    if not v or v in ("none", "transparent", "inherit", "currentcolor") or v.startswith("url("): return None
    if v.startswith("#"):
        h = v[1:]
        if len(h) in (3, 4): h = "".join(c * 2 for c in h[:3])
        try: return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
        except ValueError: return None
    m = re.match(r"rgba?\(([^)]*)\)", v)
    if m:
        try: return tuple(int(float(x.strip().rstrip("%")) * (2.55 if "%" in x else 1)) for x in m.group(1).split(",")[:3])
        except ValueError: return None
    return NAMED.get(v)


def is_grey(c) -> bool: return max(c) - min(c) <= 24


def svg_stats(svg: str) -> dict:
    try: root = etree.fromstring(svg.encode())
    except Exception: return {"parse_ok": False}
    shapes, colours, gradient = 0, set(), False
    for el in root.iter():
        if not isinstance(el.tag, str): continue
        tag = etree.QName(el).localname
        if tag in ("linearGradient", "radialGradient"): gradient = True
        paints = {k: el.get(k) for k in ("fill", "stroke", "stop-color") if el.get(k)}
        for k, v in PAINT.findall(el.get("style", "")): paints[k] = v
        for k, v in paints.items():
            c = parse_color(v)
            if c: colours.add(c)
        if tag in DRAWABLE:
            shapes += max(1, len(re.findall(r"[Mm]", el.get("d", "")))) if tag == "path" else 1
            if "fill" not in paints and tag not in ("line", "polyline", "use", "text") and not _inherits_fill(el): colours.add((0, 0, 0))
    non_grey = {c for c in colours if not is_grey(c)}
    return {"parse_ok": True, "n_shapes": shapes, "n_colours": len(colours), "n_non_grey": len(non_grey), "gradient": gradient}


def _inherits_fill(el) -> bool:
    p = el.getparent()
    while p is not None:
        if p.get("fill") or "fill" in (p.get("style") or ""): return True
        p = p.getparent()
    return False


# ------------------------------------------------------------------------------------------------------------------------------------ bins
BINS = {   # (upper bound inclusive, label); set from the histograms, see the module docstring
    "shapes": [(1, "1"), (4, "2-4"), (9, "5-9"), (19, "10-19"), (39, "20-39"), (10 ** 9, "40+")],
}


def shape_bin(n: int) -> str: return next(lab for ub, lab in BINS["shapes"] if n <= ub)


def colour_class(st: dict) -> str:
    """bw: only black / white / grey; mono: one non-grey colour (+ greys); few: 2-4 non-grey; multi: 5+ non-grey."""
    k = st["n_non_grey"]
    return "bw" if k == 0 else "mono" if k == 1 else "few" if k <= 4 else "multi"


def visual_tags(svg: str) -> dict:
    st = svg_stats(svg)
    if not st.get("parse_ok"): return {"parse_ok": False}
    return {**st, "shape_bin": shape_bin(st["n_shapes"]), "colour": colour_class(st)}
