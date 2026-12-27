"""Ordered seed filters. Each returns (ok, reason). Drop counts are logged per reason."""
from __future__ import annotations

import io
from collections import Counter

import numpy as np
from lxml import etree
from PIL import Image

BANNED_TAGS = {"image", "script", "foreignObject", "text", "tspan", "textPath"}  # text dropped in v1 (plan P1.3.6)


def structural_check(svg: str) -> str | None:
    """Filter 2: no <image>, external href, <script>, <foreignObject>, <text> (v1). Returns drop reason or None."""
    root = etree.fromstring(svg.encode())
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        ln = etree.QName(el.tag).localname
        if ln in BANNED_TAGS:
            return f"banned_tag:{ln}"
        for k, v in el.attrib.items():
            if etree.QName(k).localname == "href" and not v.startswith("#"):
                return "external_href"
            if "javascript:" in v.lower() or (k.startswith("on") and len(k) > 2 and k[2:].isalpha()):
                return "script_attr"
    return None


def blank_check(png: bytes, min_std: float, min_nonwhite: float, max_nonwhite: float) -> str | None:
    """Filter 4: render must not be blank or near-solid."""
    rgb = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(float)
    if rgb.std() <= min_std:
        return "blank_or_flat"
    nonwhite = float((rgb.min(axis=2) < 245).mean())
    if not (min_nonwhite <= nonwhite <= max_nonwhite):
        return "nonwhite_ratio"
    return None


class DropCounter(Counter):
    def log(self, reason: str) -> None:
        self[reason] += 1
