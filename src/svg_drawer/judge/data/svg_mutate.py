"""V5: code-level SVG mutations (recolor one fill, delete one element, mirror horizontally, translate)."""
from __future__ import annotations

import random
import re

from lxml import etree

SHAPES = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon"}
_HEX = re.compile(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b")


def _shapes(root):
    return [e for e in root.iter() if isinstance(e.tag, str) and etree.QName(e.tag).localname in SHAPES]


def _viewbox_w(root) -> float:
    vb = root.get("viewBox")
    if vb:
        try:
            return float(re.split(r"[ ,]+", vb.strip())[2])
        except (IndexError, ValueError):
            pass
    try:
        return float(re.sub(r"[a-z%]+", "", root.get("width", "100")))
    except ValueError:
        return 100.0


def _wrap_children(root, attrs: dict):
    g = etree.SubElement(root, "{http://www.w3.org/2000/svg}g", attrs)
    for ch in [c for c in root if c is not g and isinstance(c.tag, str) and etree.QName(c.tag).localname != "defs"]:
        g.append(ch)


def mutate(svg: str, kind: str, rng: random.Random) -> str | None:
    root = etree.fromstring(svg.encode())
    shapes = _shapes(root)
    if kind == "recolor":
        cands = [e for e in shapes if _HEX.fullmatch(e.get("fill", "") or "")]
        if not cands:
            return None
        e = rng.choice(cands)
        e.set("fill", "#%06x" % rng.randrange(0x1000000))
    elif kind == "delete":
        if len(shapes) < 2:
            return None
        e = rng.choice(shapes)
        e.getparent().remove(e)
    elif kind == "mirror":
        w = _viewbox_w(root)
        _wrap_children(root, {"transform": f"translate({w:g},0) scale(-1,1)"})
    elif kind == "translate":
        w = _viewbox_w(root)
        _wrap_children(root, {"transform": f"translate({w * rng.choice([-0.15, 0.15]):g},0)"})
    else:
        raise ValueError(kind)
    return etree.tostring(root, encoding="unicode")


KINDS = ["recolor", "delete", "mirror", "translate"]
