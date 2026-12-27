"""Analysis of the per-item binary teacher (H4-H8). Reads data/ruler/peritem/*.jsonl, writes data/ruler/peritem/report.md (+ group contact sheet).
usage: ruler_peritem_report.py"""
import json, itertools, collections
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from svg_drawer.generative_svg.rl.ruler_judge import aggregate
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "data/ruler/peritem"; W = np.array([5, 5, 5, 4, 5, 5], float)
def jl(p): return [json.loads(l) for l in open(p)] if Path(p).exists() else []
def wm(v): return float((np.asarray(v, float) * W).sum() / W.sum())
def auc(p, n):
    p, n = np.asarray(p), np.asarray(n); return float(((p[:, None] > n[None]).sum() + .5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n)))
L = []

# ---- pilot: references vs own / other rubric ------------------------------------------------------------------------------------------
P = {r["key"]: r["p"] for r in jl(D / "pilot_q3vl_binary.jsonl") if all(x is not None for t in r["p"].values() for x in t)}
old = {}
for r in jl(ROOT / "data/ruler/validate_paper_1000/q3vl.jsonl"):
    if r["s"]: old[r["key"]] = r["s"]
variants = {"bin>=0.7 p(yes)": lambda p: wm(p["0.7"]), "bin>=0.9 p(yes)": lambda p: wm(p["0.9"]), "bin mix (p7+p9)/2": lambda p: (wm(p["0.7"]) + wm(p["0.9"])) / 2,
            "bin>=0.7 hard": lambda p: wm(np.array(p["0.7"]) > .5), "bin>=0.9 hard": lambda p: wm(np.array(p["0.9"]) > .5)}
ids = sorted({k[:-4] for k in P if k.endswith("|own")} & {k[:-6] for k in P if k.endswith("|other")})
L += [f"## Pilot: {len(ids)} reference images, own vs another prompt's rubric (Qwen3-VL-8B teacher, 1000 px)", "",
      "| reward | R own | R other | AUC own>other | own R>=0.9 | own R>=0.7 | constant item vectors (own, spread<0.05) | mean item spread (own) | p(yes) in (0.05,0.95) |", "|---|---|---|---|---|---|---|---|---|"]
for n, f in variants.items():
    ro = np.array([f(P[k + "|own"]) for k in ids]); rt = np.array([f(P[k + "|other"]) for k in ids]); key = "0.7" if "0.7" in n else "0.9" if "0.9" in n else None
    mats = [np.array(P[k + "|own"][key] if key else (np.array(P[k + "|own"]["0.7"]) + np.array(P[k + "|own"]["0.9"])) / 2) for k in ids]
    spread = np.array([m.max() - m.min() for m in mats]); allp = np.concatenate([np.array(P[k + "|own"][t]) for k in ids for t in ("0.7", "0.9")])
    L.append(f"| {n} | {ro.mean():.3f} | {rt.mean():.3f} | {auc(ro, rt):.3f} | {np.mean(ro >= .9):.0%} | {np.mean(ro >= .7):.0%} | {np.mean(spread < .05):.0%} | {spread.mean():.2f} | {np.mean((allp > .05) & (allp < .95)):.0%} |")
oi = [k for k in ids if k + "|own" in old and k + "|other" in old]
if oi:
    ro = np.array([aggregate(old[k + "|own"]) for k in oi]); rt = np.array([aggregate(old[k + "|other"]) for k in oi]); sp = np.array([max(old[k + "|own"]) - min(old[k + "|own"]) for k in oi])
    L.append(f"| (reference) paper score prompt, same 8B | {ro.mean():.3f} | {rt.mean():.3f} | {auc(ro, rt):.3f} | {np.mean(ro >= .9):.0%} | {np.mean(ro >= .7):.0%} | {np.mean(sp < .05):.0%} | {sp.mean():.2f} | – |")
L += ["", "Agreement of the per-item reward with the paper-prompt R on own pairs (Spearman, n=%d): " % len(oi) +
      ", ".join(f"{n} {spearmanr([f(P[k + '|own']) for k in oi], [aggregate(old[k + '|own']) for k in oi])[0]:.2f}" for n, f in list(variants.items())[:3]) if oi else ""]
# per-item mean p(yes) by item
L += ["", "Mean p(yes) per rubric item on own pairs (items 1-6):", "- >=0.7: " + " ".join(f"{np.mean([P[k + '|own']['0.7'][i] for k in ids]):.2f}" for i in range(6)), "- >=0.9: " + " ".join(f"{np.mean([P[k + '|own']['0.9'][i] for k in ids]):.2f}" for i in range(6))]

# ---- rollouts: within-group behaviour --------------------------------------------------------------------------------------------------
M = {m["gid"]: m for m in jl(ROOT / "data/ruler/rollouts/meta.jsonl")}
B = {r["key"]: r["p"] for r in jl(D / "rollouts_q3vl_binary.jsonl")}
S = {n: {r["key"]: r["s"] for r in jl(D / f"rollouts_{n}_paper.jsonl") if r["s"]} for n in ("q3vl", "ds")}
R = {"bin>=0.7": {k: wm(p["0.7"]) for k, p in B.items() if None not in p["0.7"]}, "bin>=0.9": {k: wm(p["0.9"]) for k, p in B.items() if None not in p["0.9"]},
     "bin mix": {k: (wm(p["0.7"]) + wm(p["0.9"])) / 2 for k, p in B.items() if None not in p["0.7"] and None not in p["0.9"]},
     "8B paper-prompt score": {k: aggregate(s) for k, s in S["q3vl"].items()}, "DeepSeek paper-prompt score": {k: aggregate(s) for k, s in S["ds"].items()}}
groups = collections.defaultdict(list)
for g, m in M.items():
    if m["rendered"] and all(g in r for r in R.values()): groups[m["pid"]].append(g)
groups = {p: gs for p, gs in groups.items() if len(gs) >= 4}
nroll = sum(m["rendered"] for m in M.values())
L += ["", f"## Policy rollouts: {len(M)} sampled, {sum(m['finished'] for m in M.values())} finished, {sum(m['has_svg'] for m in M.values())} with an SVG, {nroll} rendered; "
      f"{len(groups)} prompts with >=4 rendered rollouts scored by all judges ({sum(len(g) for g in groups.values())} rollouts)", "",
      "| judge | mean R | within-group std | groups with std<0.02 | tied pairs (|d|<0.01) |", "|---|---|---|---|---|"]
for n, r in R.items():
    sd = [np.std([r[g] for g in gs]) for gs in groups.values()]; ties = np.mean([abs(r[a] - r[b]) < .01 for gs in groups.values() for a, b in itertools.combinations(gs, 2)])
    L.append(f"| {n} | {np.mean([r[g] for gs in groups.values() for g in gs]):.3f} | {np.mean(sd):.3f} | {np.mean(np.array(sd) < .02):.0%} | {ties:.0%} |")
names = list(R); L += ["", "Mean within-group Spearman between judges (groups where both vary):", "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
for a in names:
    row = []
    for b in names:
        v = [spearmanr([R[a][g] for g in gs], [R[b][g] for g in gs])[0] for gs in groups.values()]; v = [x for x in v if x == x]; row.append(f"{np.mean(v):.2f} (n={len(v)})")
    L.append(f"| {a} | " + " | ".join(row) + " |")
# contact sheet of 2 groups
try:
    from PIL import Image, ImageDraw
    sheet = []
    for pid in list(groups)[:3]:
        gs = sorted(groups[pid], key=lambda g: -R["bin mix"][g])[:8]; tiles = []
        for g in gs:
            im = Image.open(ROOT / "data/ruler/rollouts/png" / f"{g}.png").convert("RGB").resize((200, 200)); d = ImageDraw.Draw(im)
            d.text((3, 2), f"7:{R['bin>=0.7'][g]:.2f} 9:{R['bin>=0.9'][g]:.2f}", fill=(200, 0, 0)); d.text((3, 14), f"8B:{R['8B paper-prompt score'][g]:.2f} DS:{R['DeepSeek paper-prompt score'][g]:.2f}", fill=(0, 0, 200)); tiles.append(im)
        row = Image.new("RGB", (200 * len(tiles), 200), "white")
        for i, t in enumerate(tiles): row.paste(t, (200 * i, 0))
        sheet.append(row)
    if sheet:
        out = Image.new("RGB", (max(s.width for s in sheet), 200 * len(sheet)), "white")
        for i, s in enumerate(sheet): out.paste(s, (0, 200 * i))
        out.save(D / "groups.png"); L += ["", "Contact sheet (rows = prompts, sorted by bin mix): data/ruler/peritem/groups.png"]
except Exception as e: L.append(f"(contact sheet failed: {e})")
(D / "report.md").write_text("\n".join(L)); print("\n".join(L))
