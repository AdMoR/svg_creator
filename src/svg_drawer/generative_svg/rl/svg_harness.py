"""A small SVG editing harness for LLM agents: parse a flat SVG (absolute paths M L C A Z, as in the RULER dataset), apply deterministic operators with a
strength parameter, and measure the visible effect (changed ink, size, placement) against the original. The LLM chooses elements, operators and strengths;
the code guarantees and measures the magnitude. No arbitrary code or raw SVG rewriting is exposed."""
from __future__ import annotations

import colorsys
import io
import math
import random
import re
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from svg_drawer.common.seeds.render import render_png

NUM = r"-?\d*\.?\d+(?:[eE][-+]?\d+)?"
COORD_IDX = {"M": [0, 1], "L": [0, 1], "C": [0, 1, 2, 3, 4, 5], "A": [0, 1, 5, 6], "Z": []}   # indices of coordinate arguments per command
NARGS = {"M": 2, "L": 2, "C": 6, "A": 7, "Z": 0}


def parse_d(d: str) -> list[list]:
    toks = re.findall(rf"[MLCAZ]|{NUM}", d); out, i = [], 0
    while i < len(toks):
        c = toks[i]; i += 1
        if c not in NARGS: raise ValueError(f"unsupported path token {c}")
        n = NARGS[c]; out.append([c, [float(x) for x in toks[i:i + n]]]); i += n
    return out


def fmt_d(cmds: list[list], dec: int = 2) -> str: return " ".join(c + (" " + " ".join(f"{v:.{dec}f}".rstrip("0").rstrip(".") for v in a) if a else "") for c, a in cmds)


def decimals(S: float) -> int:
    """Coordinate decimals for a canvas of width S: 2 on the 1000-unit canvas (unchanged), more on smaller ones (ColorSVG uses 100 units,
    where 2 decimals visibly moved the shapes and failed the ladder parser check)."""
    return 2 + max(0, math.ceil(math.log10(1000 / S)) + 1) if 0 < S < 1000 else 2


@dataclass
class Elem:
    attrs: str            # attribute string without d and transform
    cmds: list
    transform: str = ""

    def svg(self, dec: int = 2) -> str: return f'<path {self.attrs} d="{fmt_d(self.cmds, dec)}"' + (f' transform="{self.transform}"' if self.transform else "") + "/>"

    def points(self) -> np.ndarray:
        p = []
        for c, a in self.cmds:
            for k in range(0, len(COORD_IDX[c]), 2) if c != "A" else (0,):
                pass
            if c in ("M", "L"): p.append(a[:2])
            elif c == "C": p += [a[0:2], a[2:4], a[4:6]]
            elif c == "A": p.append(a[5:7])
        return np.array(p) if p else np.zeros((1, 2))

    def bbox(self): pts = self.points(); return pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()


@dataclass
class Doc:
    head: str
    elems: list[Elem]
    wrap: str = ""                       # transform applied to the whole drawing
    S: float = 1000.0
    log: list = field(default_factory=list)

    @classmethod
    def parse(cls, svg: str) -> "Doc":
        m = re.match(r"\s*(<svg[^>]*>)(.*)</svg>\s*$", svg, re.S)
        head, body = m.group(1), m.group(2); els = []
        for t in re.findall(r"<path\b[^>]*?/?>", body, re.S):
            d = re.search(r'\sd="([^"]*)"', t).group(1); attrs = re.sub(r'\s(d|transform)="[^"]*"', "", t)[len("<path"):].rstrip("/>").strip()
            els.append(Elem(attrs, parse_d(d)))
        vb = re.search(r'viewBox="([\d.\s-]*)"', head); S = float(vb.group(1).split()[2]) if vb else 1000.0
        return cls(head, els, "", S)

    @property
    def dec(self) -> int: return decimals(self.S)

    def copy(self) -> "Doc": return Doc(self.head, [Elem(e.attrs, [[c, list(a)] for c, a in e.cmds], e.transform) for e in self.elems], self.wrap, self.S, list(self.log))

    def svg(self, only: list[int] | None = None) -> str:
        body = "".join(e.svg(self.dec) for i, e in enumerate(self.elems) if only is None or i in only)
        return self.head + (f'<g transform="{self.wrap}">{body}</g>' if self.wrap else body) + "</svg>"

    def render(self, size: int = 512, only=None) -> bytes | None: return render_png(self.svg(only), size)

    def table(self) -> list[dict]:
        base = ink(self.render(128)); rows = []
        for i, e in enumerate(self.elems):
            x0, y0, x1, y1 = e.bbox(); share = ink(self.render(128, [i])).sum() / max(base.sum(), 1)
            rows.append({"id": i, "fill": re.search(r'fill="([^"]*)"', e.attrs).group(1) if "fill=" in e.attrs else "?", "segments": len(e.cmds),
                         "bbox_pct": [round(100 * v / self.S) for v in (x0, y0, x1, y1)], "ink_share": round(float(share), 2)})
        return rows

    # ---- operators ------------------------------------------------------------------------------------------------------------------------
    def apply(self, op: str, ids: list[int], p: dict, seed: int = 0) -> "Doc":
        d = self.copy(); rng = random.Random(seed); ids = [i for i in ids if 0 <= i < len(d.elems)] or list(range(len(d.elems)))
        if op == "jitter":                       # amp: fraction of the canvas, e.g. 0.01 subtle, 0.03 clear, 0.06 heavy
            amp = float(p.get("amp", 0.03)) * d.S
            for i in ids:
                for c, a in d.elems[i].cmds:
                    for k in COORD_IDX[c]: a[k] += rng.uniform(-amp, amp)
        elif op == "polygonize":                 # prob: share of curve/arc segments replaced by straight lines
            pr = float(p.get("prob", 0.7))
            for i in ids:
                new = []
                for c, a in d.elems[i].cmds:
                    new.append(["L", a[-2:]] if c in ("C", "A") and rng.random() < pr else [c, a])
                d.elems[i].cmds = new
        elif op == "quantize":                   # grid: fraction of the canvas; coordinates snap to the grid
            g = max(float(p.get("grid", 0.04)) * d.S, 1e-6)
            for i in ids:
                for c, a in d.elems[i].cmds:
                    for k in COORD_IDX[c]: a[k] = round(a[k] / g) * g
        elif op == "stretch":                    # sx, sy about the element's bbox centre
            sx, sy = float(p.get("sx", 1.4)), float(p.get("sy", 0.7))
            for i in ids:
                x0, y0, x1, y1 = d.elems[i].bbox(); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                d.elems[i].transform = f"translate({cx:.1f} {cy:.1f}) scale({sx} {sy}) translate({-cx:.1f} {-cy:.1f}) " + d.elems[i].transform
        elif op == "drop":                       # remove the chosen elements (a missing component)
            keep = [e for i, e in enumerate(d.elems) if i not in set(ids)]
            if not keep: raise ValueError("cannot drop every element")
            d.elems = keep
        elif op == "scramble":                   # rot: max rotation in degrees, move: max displacement (fraction of canvas), applied per element
            rot, mv = float(p.get("rot", 40)), float(p.get("move", 0.1)) * d.S
            for i in ids:
                x0, y0, x1, y1 = d.elems[i].bbox(); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                d.elems[i].transform = f"translate({rng.uniform(-mv, mv):.1f} {rng.uniform(-mv, mv):.1f}) rotate({rng.uniform(-rot, rot):.1f} {cx:.1f} {cy:.1f}) " + d.elems[i].transform
        elif op == "cut":                        # prob: share of segments turned into gaps (broken contours)
            pr = float(p.get("prob", 0.15))
            for i in ids:
                new = []
                for j, (c, a) in enumerate(d.elems[i].cmds):
                    new.append(["M", a[-2:]] if j > 0 and c in ("L", "C", "A") and rng.random() < pr else [c, a])
                d.elems[i].cmds = new
        elif op == "fragments":                  # n small stray shapes, size as a fraction of the canvas
            n, sz = int(p.get("n", 12)), float(p.get("size", 0.025)) * d.S
            allb = np.array([e.bbox() for e in d.elems]); x0, y0, x1, y1 = allb[:, 0].min(), allb[:, 1].min(), allb[:, 2].max(), allb[:, 3].max()
            fills = [m.group(1) for e in d.elems for m in [re.search(r'fill="(#[0-9a-fA-F]{6})"', e.attrs)] if m] or ["#000000"]
            for _ in range(n):
                cx, cy, r = rng.uniform(x0, x1), rng.uniform(y0, y1), sz * rng.uniform(0.5, 1.5)
                d.elems.append(Elem(f'fill="{rng.choice(fills)}" fill-opacity="1.0"', [["M", [cx, cy - r]], ["L", [cx + r, cy]], ["L", [cx, cy + r]], ["L", [cx - r * 0.6, cy]], ["Z", []]]))
        elif op == "recolor":                    # hue: degrees of hue rotation (60-180 clashes); the chosen elements only
            hue = float(p.get("hue", 120)) / 360
            for i in ids:
                def sub(m):
                    h = m.group(1).lstrip("#"); r, g_, b = (int(h[k:k + 2], 16) / 255 for k in (0, 2, 4)); hh, l, sa = colorsys.rgb_to_hls(r, g_, b)
                    r, g_, b = colorsys.hls_to_rgb((hh + hue) % 1, min(max(l, 0.3), 0.7), max(sa, 0.6))
                    return 'fill="#%02x%02x%02x"' % (round(r * 255), round(g_ * 255), round(b * 255))
                d.elems[i].attrs = re.sub(r'fill="(#[0-9a-fA-F]{6})"', sub, d.elems[i].attrs)
        elif op == "opacity":                    # value 0-1: fill opacity of the chosen elements (washed-out / inconsistent rendering)
            v = float(p.get("value", 0.4))
            for i in ids:
                a = d.elems[i].attrs; d.elems[i].attrs = re.sub(r'fill-opacity="[^"]*"', f'fill-opacity="{v}"', a) if "fill-opacity" in a else a + f' fill-opacity="{v}"'
        elif op == "scale_all":                  # s about the canvas centre (whole drawing)
            s = float(p.get("s", 0.3)); c = d.S / 2; d.wrap = f"translate({c} {c}) scale({s}) translate({-c} {-c}) " + d.wrap
        elif op == "shift_all":                  # dx, dy: fractions of the canvas (whole drawing)
            d.wrap = f"translate({float(p.get('dx', 0)) * d.S:.1f} {float(p.get('dy', 0)) * d.S:.1f}) " + d.wrap
        else: raise ValueError(f"unknown operator {op}")
        d.log.append({"op": op, "ids": ids, **p}); return d


def ink(png: bytes | None) -> np.ndarray:
    if not png: return np.zeros((1, 1), bool)
    return np.asarray(Image.open(io.BytesIO(png)).convert("L"), float) / 255 < 0.93


def rgb(png: bytes) -> np.ndarray: return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), float) / 255


def gray(png: bytes) -> np.ndarray: return np.asarray(Image.open(io.BytesIO(png)).convert("L"), float) / 255


def diagnostics(orig: Doc, cur: Doc, size: int = 256) -> dict:
    po, pc = orig.render(size), cur.render(size)
    if not pc: return {"error": "render failed"}
    io_, ic = ink(po), ink(pc); go, gc = gray(po), gray(pc); n = max(int(io_.sum()), 1)
    def bb(m):
        if not m.any(): return (0.0, 0.0, 0.0, 0.0)
        ys, xs = np.where(m); return xs.min() / size, ys.min() / size, (xs.max() + 1) / size, (ys.max() + 1) / size
    bo, bc = bb(io_), bb(ic); ao, ac = (bo[2] - bo[0]) * (bo[3] - bo[1]), (bc[2] - bc[0]) * (bc[3] - bc[1])
    cc = float(((np.abs(rgb(po) - rgb(pc)).max(2) > 0.25) & io_).sum() / n)
    return {"change_rel": round(float((np.abs(go - gc) > 0.1).sum() / n), 3), "color_change": round(cc, 3), "ink_ratio": round(float(ic.sum() / n), 3), "bbox_ratio": round(float(ac / max(ao, 1e-6)), 3),
            "center_shift": round(float(np.hypot((bc[0] + bc[2]) / 2 - (bo[0] + bo[2]) / 2, (bc[1] + bc[3]) / 2 - (bo[1] + bo[3]) / 2)), 3)}


RULES = {1: ("concept readability: pieces scrambled so the subject no longer reads, same canvas use", lambda m: m["change_rel"] >= 0.6 and m["ink_ratio"] >= 0.5 and 0.6 <= m["bbox_ratio"] <= 1.6),
         2: ("components and cues: one or more parts removed, the rest intact", lambda m: 0.1 <= m["change_rel"] <= 0.8 and m["ink_ratio"] >= 0.35 and m["bbox_ratio"] >= 0.5),
         3: ("silhouette: visible shape change, same size and place", lambda m: 0.25 <= m["change_rel"] <= 1.5 and 0.8 <= m["bbox_ratio"] <= 1.25 and 0.7 <= m["ink_ratio"] <= 1.4),
         4: ("composition: pushed off-centre or cropped, or tiny and displaced", lambda m: (m["center_shift"] >= 0.3 or m["ink_ratio"] <= 0.55 or (m["bbox_ratio"] <= 0.3 and m["center_shift"] >= 0.15)) and m["ink_ratio"] >= 0.04),
         5: ("rendering finish: stray fragments or broken contours, same size and place", lambda m: 0.05 <= m["change_rel"] <= 0.9 and 0.8 <= m["ink_ratio"] <= 1.5 and m["bbox_ratio"] >= 0.8),
         6: ("style cohesion: clashing colours or washed-out parts, shapes unchanged", lambda m: m["color_change"] >= 0.3 and 0.9 <= m["ink_ratio"] <= 1.1 and 0.9 <= m["bbox_ratio"] <= 1.1)}
OPS = {1: ["scramble", "stretch", "jitter"], 2: ["drop"], 3: ["jitter", "polygonize", "quantize", "stretch"], 4: ["scale_all", "shift_all"], 5: ["fragments", "cut", "jitter"], 6: ["recolor", "opacity"]}
