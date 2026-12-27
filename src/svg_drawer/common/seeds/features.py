"""Deterministic complexity features for a normalized SVG + its render."""
from __future__ import annotations

import re

import numpy as np
from lxml import etree

SHAPES = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "text", "use"}
_CMD = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]")
_COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|rgba?\([^)]*\)|\b(?:red|green|blue|black|white|yellow|orange|purple|pink|gray|grey|brown|cyan|magenta|lime|navy|teal|maroon|olive|silver|gold)\b")


def svg_features(svg: str, rgb: np.ndarray, n_tokens: int) -> dict:
    root = etree.fromstring(svg.encode())
    n_elements = n_path_cmds = 0
    has_gradient = has_transform = False
    stroke_only = True
    saw_fill = False
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        ln = etree.QName(el.tag).localname
        if ln in SHAPES:
            n_elements += 1
        if ln in ("linearGradient", "radialGradient"):
            has_gradient = True
        if ln == "path":
            n_path_cmds += len(_CMD.findall(el.get("d", "")))
        if "transform" in el.attrib:
            has_transform = True
        if ln in SHAPES and ln != "use":
            fill = el.get("fill", "")
            style = el.get("style", "")
            if (fill and fill != "none") or ("fill:" in style and "fill:none" not in style.replace(" ", "")) or not fill:
                if not (fill == "none"):
                    saw_fill = True
    stroke_only = not saw_fill
    colors = set(m.lower() for m in _COLOR.findall(svg))
    nonwhite = float((rgb.min(axis=2) < 245).mean())
    return {
        "n_elements": n_elements,
        "n_path_cmds": n_path_cmds,
        "n_colors": len(colors),
        "has_gradient": has_gradient,
        "has_stroke_only": bool(stroke_only),
        "has_transform": has_transform,
        "svg_tokens": n_tokens,
        "bbox_fill_ratio": bbox_fill_ratio(rgb),
        "nonwhite_ratio": nonwhite,
    }


def bbox_fill_ratio(rgb: np.ndarray) -> float:
    mask = rgb.min(axis=2) < 245
    if not mask.any():
        return 0.0
    ys, xs = np.where(mask)
    area = (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)
    return float(area / mask.size)


def complexity_score(df) -> "np.ndarray":
    """Z-scored mix of complexity features (log1p to tame heavy tails)."""
    cols = ["n_elements", "n_path_cmds", "n_colors", "svg_tokens"]
    z = []
    for c in cols:
        v = np.log1p(df[c].astype(float).to_numpy())
        sd = v.std() or 1.0
        z.append((v - v.mean()) / sd)
    return np.mean(z, axis=0)
