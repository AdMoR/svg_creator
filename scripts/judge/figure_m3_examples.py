"""Visual examples of M3a (within-prompt agreement) and M3b (best-of-n gain) on generation-0 policy drawings, for two judges.
-> ruler/figures/m3_examples.png."""
import base64
import collections
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from svg_drawer.judge.experiment.gate import GATE_DIR  # noqa: E402

D = ROOT / "data/judge_loop/initial"; J = ["v3_10k", "big_v6", "untrained"]; LAB = {"v3_10k": "v3_10k", "big_v6": "big_v6", "untrained": "untrained"}
COL = {"v3_10k": "#4c6ef5", "big_v6": "#ae3ec9", "untrained": "#5c636a"}; OK, BAD, INK, MUTED = "#2f9e44", "#e03131", "#1f2328", "#59636e"
GAP = .1
XS = (.6, .78, .96)


def pick_prompts(G):
    by = collections.defaultdict(list)
    for n in G[J[0]]: by[n.rsplit("_", 1)[0]].append(n)
    rows = []
    for rid, ns in by.items():
        pairs = [(a, b) for i, a in enumerate(ns) for b in ns[i + 1:] if abs(G[J[0]][a]["p27"] - G[J[0]][b]["p27"]) >= GAP]
        if len(ns) < 4 or not pairs: continue
        ag = {j: sum((G[j][a]["p08"] - G[j][b]["p08"]) * (G[j][a]["p27"] - G[j][b]["p27"]) > 0 for a, b in pairs) for j in J}
        rows.append((ag[J[0]] - ag[J[1]], len(pairs), rid, ns))
    rows.sort(reverse=True)
    return [r[2:] for r in rows[:3]] + [r[2:] for r in rows[-1:]]   # 3 where the judges differ most + the one most in big_v6's favour


def main():
    G = {j: {g["name"]: g for g in json.loads((D / f"{j}.json").read_text())["gate"]} for j in J}
    meta = {json.loads(l)["name"]: json.loads(l) for l in open(GATE_DIR / "rows.jsonl")}
    P = pick_prompts(G)
    fig = plt.figure(figsize=(17, 4.3 * len(P) + 1.2), dpi=105)
    gs = fig.add_gridspec(len(P), 6, width_ratios=[1, 1, 1, 1, 1.95, 1.55], hspace=.85, wspace=.18)
    site = []
    for r, (rid, ns) in enumerate(P):
        ns = sorted(ns, key=lambda n: -G[J[0]][n]["p27"]); p27 = [G[J[0]][n]["p27"] for n in ns]; letter = "ABCD"
        pick = {j: max(range(4), key=lambda i: G[j][ns[i]]["p08"]) for j in J}; best = 0; rnd = sum(p27) / 4
        imgs = []
        for i, n in enumerate(ns):
            ax = fig.add_subplot(gs[r, i]); im = Image.open(GATE_DIR / f"{n}.png").convert("RGB"); ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_color("#dee2e6")
            if i == best: ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec="#f08c00", lw=4))
            tags = [f"pick: {LAB[j]}" for j in J if pick[j] == i]
            ax.set_title(f"{letter[i]}   27B {p27[i]:.2f}" + ("  (27B pick)" if i == best else ""), fontsize=9, loc="left", color=INK, fontweight="bold" if i == best else "normal")
            [ax.text(0, -.05 - .11 * q, f"{LAB[j]} {G[j][n]['p08']:.2f}", transform=ax.transAxes, fontsize=8, color=COL[j], va="top") for q, j in enumerate(J)]
            for k, t in enumerate(tags): ax.text(.98, .04 + .1 * k, t, transform=ax.transAxes, ha="right", fontsize=8, color="white", bbox=dict(boxstyle="round,pad=.25", fc=COL[t.split(": ")[1]], ec="none"))
            b = io.BytesIO(); im2 = im.copy(); im2.thumbnail((150, 150)); im2.save(b, "WEBP", quality=80); imgs.append("data:image/webp;base64," + base64.b64encode(b.getvalue()).decode())
        if r == 0: fig.text(.13, 1 - .6 / (4.3 * len(P) + 1.2), "", fontsize=1)
        # M3a panel
        ax = fig.add_subplot(gs[r, 4]); ax.axis("off"); pairs = [(i, k) for i in range(4) for k in range(i + 1, 4) if p27[i] - p27[k] >= GAP]
        ax.text(0, 1.02, f"M3a: pairs with 27B gap >= {GAP}", fontsize=9.5, fontweight="bold", color=INK, transform=ax.transAxes)
        [ax.text(c, .9, LAB[j], fontsize=8.5, color=COL[j], transform=ax.transAxes, ha="center") for c, j in zip(XS, J)]
        tot = {j: 0 for j in J}; prs = []
        for q, (i, k) in enumerate(pairs):
            y = .78 - q * .13; ax.text(0, y, f"{letter[i]} > {letter[k]} ({p27[i]:.2f} / {p27[k]:.2f})", fontsize=8.5, color=INK, transform=ax.transAxes)
            row = {"a": letter[i], "b": letter[k], "p27a": p27[i], "p27b": p27[k]}
            for c, j in zip(XS, J):
                good = G[j][ns[i]]["p08"] > G[j][ns[k]]["p08"]; tot[j] += good; row[j] = bool(good)
                ax.text(c, y, "agrees" if good else "rev.", fontsize=8.5, color=OK if good else BAD, transform=ax.transAxes, ha="center", fontweight="bold")
            prs.append(row)
        ax.text(0, .78 - len(pairs) * .13 - .04, "agreement", fontsize=8.5, color=MUTED, transform=ax.transAxes)
        for c, j in zip(XS, J): ax.text(c, .78 - len(pairs) * .13 - .04, f"{tot[j]}/{len(pairs)}", fontsize=10, color=COL[j], transform=ax.transAxes, ha="center", fontweight="bold")
        # M3b panel
        ax = fig.add_subplot(gs[r, 5]); ax.axis("off")
        ax.text(0, 1.02, "M3b: 27B score of each pick", fontsize=9.5, fontweight="bold", color=INK, transform=ax.transAxes)
        lines = [("27B pick (oracle)", p27[best], "#f08c00"), ("random pick (mean)", rnd, MUTED)] + [(f"{LAB[j]} picks {letter[pick[j]]}", p27[pick[j]], COL[j]) for j in J]
        for q, (t, v, c) in enumerate(lines):
            y = .84 - q * .15; ax.text(0, y, t, fontsize=8.5, color=INK, transform=ax.transAxes, va="center")
            ax.add_patch(Rectangle((.55, y - .045), .42 * v / max(p27[best], 1e-6), .09, transform=ax.transAxes, color=c))
            ax.text(.55 + .42 * v / max(p27[best], 1e-6) + .01, y, f"{v:.2f}", fontsize=8, color=INK, transform=ax.transAxes, va="center")
        gains = {j: (p27[pick[j]] - rnd) / (p27[best] - rnd) for j in J}
        ax.text(0, .84 - 5 * .15, "gain: " + "   ".join(f"{LAB[j]} {gains[j]:+.2f}" for j in J), fontsize=8, color=MUTED, transform=ax.transAxes, va="center")
        instr = meta[ns[0]]["instruction"]
        fig.axes[-6].text(0, 1.2, f"Prompt {r + 1}: {instr[:95]}{'…' if len(instr) > 95 else ''}", transform=fig.axes[-6].transAxes, fontsize=9.5, color=INK, style="italic")
        site.append({"instruction": instr, "imgs": imgs, "p27": p27, "p08": {j: [G[j][n]["p08"] for n in ns] for j in J}, "pick": pick, "pairs": prs, "gains": gains, "random": rnd})
    fig.suptitle("M3a and M3b on generation-0 drawings (v3_10k, big_v6, untrained): 4 drawings per prompt, sorted by the 27B score (orange frame = the 27B's pick)", fontsize=12, x=.02, ha="left", fontweight="bold", color=INK)
    fig.savefig(ROOT / "ruler/figures/m3_examples.png", bbox_inches="tight", facecolor="white")
    print("ok")


if __name__ == "__main__":
    main()
