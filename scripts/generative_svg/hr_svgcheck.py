"""Structural sanity of generated SVGs + contact sheet. usage: hr_svgcheck.py <eval_dir_name> (e.g. grid_sft50k_ep2)"""
import io, sys
from pathlib import Path
import numpy as np, pandas as pd
from lxml import etree
from PIL import Image, ImageDraw
from svg_drawer.common.config import load_config
from svg_drawer.generative_svg.rl.rewards import extract_svg

D = Path(load_config()["data_dir"]) / "hr"; name = sys.argv[1]; E = D / "eval" / name
r = pd.read_parquet(E / "scored.parquet"); ds = pd.read_parquet(D / "dataset.parquet").set_index("seed_id")
SHAPES = {"path", "rect", "circle", "ellipse", "line", "polygon", "polyline"}
def info(c):
    s = extract_svg(c); o = dict(has_svg=bool(s), wellformed=False, n_shapes=0, n_colors=0, in_view=0.0)
    if not s: return o
    try: root = etree.fromstring(s.encode())
    except Exception: return o
    o["wellformed"] = etree.QName(root.tag).localname == "svg"
    els = [e for e in root.iter() if isinstance(e.tag, str)]
    o["n_shapes"] = sum(etree.QName(e.tag).localname in SHAPES for e in els)
    o["n_colors"] = len({e.get("fill") for e in els if e.get("fill") and e.get("fill") != "none"})
    return o
r = pd.concat([r.reset_index(drop=True), pd.DataFrame([info(c) for c in r.completion])], axis=1)
def blank(i):
    f = E / "renders" / f"{i}.png"
    if not f.exists(): return np.nan
    a = np.asarray(Image.open(f).convert("RGB")).reshape(-1, 3).astype(int)
    return float((np.abs(a - a[0]).sum(1) > 30).mean())   # fraction of pixels differing from the corner/background colour
r["ink"] = [blank(i) for i in range(len(r))]
r["nonblank"] = r.ink > 0.02
keys = [c for c in ["temperature", "repetition_penalty", "top_p", "min_p"] if c in r]
r["cfg"] = r[keys].astype(str).agg("/".join, axis=1)
t = r.groupby("cfg").agg(n=("score", "size"), truncated=("truncated", "mean"), no_svg=("has_svg", lambda x: 1 - x.mean()), xml_ok=("wellformed", "mean"), renders=("r0", "mean"),
                         nonblank=("nonblank", "mean"), shapes=("n_shapes", "mean"), colors=("n_colors", "mean"), tokens=("n_tokens", "mean"), score=("score", "mean"))
print(t.round(3).to_markdown()); r.to_parquet(E / "check.parquet")
# contact sheet: per config, 8 prompts (same ones): rendered output with prompt text beneath
out = D / "plots"; S = 200
prompts = r.seed_id.unique()[:8]
rows = []
for cf in r.cfg.unique():
    ims = []
    for sid in prompts:
        g = r[(r.cfg == cf) & (r.seed_id == sid)]; i = g.index[0]; f = E / "renders" / f"{i}.png"
        im = Image.open(f).convert("RGB").resize((S, S)) if f.exists() else Image.new("RGB", (S, S), (235, 200, 200))
        c = Image.new("RGB", (S, S + 34), "white"); c.paste(im, (0, 0)); d = ImageDraw.Draw(c)
        d.text((3, S + 2), f"{'ok' if g.r0.iloc[0] else 'INVALID'} {int(g.n_tokens.iloc[0])}tok{' TRUNC' if g.truncated.iloc[0] else ''}", fill="black")
        d.text((3, S + 16), ds.loc[sid, "instruction"][:34], fill="gray"); ims.append(c)
    row = Image.new("RGB", (S * 8, S + 34), "white")
    for k, c in enumerate(ims): row.paste(c, (k * S, 0))
    rows.append((cf, row))
sheet = Image.new("RGB", (S * 8, (S + 34 + 16) * len(rows)), "white"); d = ImageDraw.Draw(sheet)
for k, (cf, row) in enumerate(rows): d.text((3, k * (S + 50) + 2), f"T/rep/top_p/min_p = {cf}", fill="blue"); sheet.paste(row, (0, k * (S + 50) + 16))
sheet.save(out / f"{name}_sheet.png"); print("saved", out / f"{name}_sheet.png")
