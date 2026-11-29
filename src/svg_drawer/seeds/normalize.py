"""SVG normalization: strip comments/metadata/editor namespaces/XML declaration, round numbers to 1 decimal."""
from __future__ import annotations

import hashlib
import re

from lxml import etree

SVG_NS = "http://www.w3.org/2000/svg"
EDITOR_NS_HINTS = ("inkscape", "sodipodi", "adobe", "illustrator", "sketch", "serif", "figma", "dc", "cc", "rdf")
_NUM = re.compile(r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
# Only geometry attributes are rounded; colors (#123456), ids, urls and styles are left untouched.
ROUND_ATTRS = {
    "d", "points", "transform", "viewBox", "x", "y", "cx", "cy", "r", "rx", "ry", "width", "height",
    "x1", "y1", "x2", "y2", "fx", "fy", "stroke-width", "stroke-miterlimit", "gradientTransform", "offset",
}


def _round_num(m: re.Match) -> str:
    s = m.group(0)
    try:
        v = round(float(s), 1)
    except ValueError:
        return s
    t = f"{v:.1f}".rstrip("0").rstrip(".")
    return "0" if t in ("-0", "") else t


def round_numbers(text: str) -> str:
    return _NUM.sub(_round_num, text)


def _localname(tag) -> str:
    return etree.QName(tag).localname if isinstance(tag, str) else ""


def normalize_svg(svg: str) -> str | None:
    """Return normalized SVG string, or None if it doesn't parse / root isn't <svg>."""
    try:
        parser = etree.XMLParser(remove_comments=True, remove_pis=True, resolve_entities=False, no_network=True, huge_tree=False)
        root = etree.fromstring(svg.encode("utf-8"), parser)
    except (etree.XMLSyntaxError, ValueError):
        return None
    if _localname(root.tag) != "svg":
        return None
    for el in list(root.iter()):
        if not isinstance(el.tag, str):
            continue
        ln = _localname(el.tag)
        ns = etree.QName(el.tag).namespace or ""
        if ln in ("metadata", "title", "desc") or (ns and ns != SVG_NS):
            if el.getparent() is not None:
                el.getparent().remove(el)
            continue
        for k in list(el.attrib):
            kns = etree.QName(k).namespace or ""
            if kns and kns not in (SVG_NS, "http://www.w3.org/1999/xlink"):
                del el.attrib[k]
            elif k in ("xml:space",) or k.startswith("data-"):
                del el.attrib[k]
    etree.cleanup_namespaces(root, keep_ns_prefixes=["xlink"] if "xlink" in etree.tostring(root).decode() else None)
    out = etree.tostring(root, encoding="unicode")
    return re.sub(r">\s+<", "><", out).strip()


def seed_id(normalized_svg: str) -> str:
    return hashlib.sha256(normalized_svg.encode("utf-8")).hexdigest()[:16]
