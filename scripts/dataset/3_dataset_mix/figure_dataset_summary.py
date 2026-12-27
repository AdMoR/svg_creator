"""Summary diagram of the dataset pipeline with data shares: sources -> tags -> pair kinds -> training base. Reads data/dataset/manifest.jsonl.

    PYTHONPATH=src .venv/bin/python scripts/dataset/3_dataset_mix/figure_dataset_summary.py -> ruler/figures/dataset_summary.png
"""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "src"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from svg_drawer.dataset.mix.manifest import MANIFEST  # noqa: E402
from svg_drawer.dataset.samples import read_jsonl  # noqa: E402

INK, MUTED = "#1f2328", "#59636e"
CAT = ["#4c6ef5", "#f08c00", "#2f9e44", "#ae3ec9", "#e8590c", "#1098ad", "#868e96"]   # fixed order, never cycled past 7 (folds into "other")
STAGE = ["#4c6ef5", "#7048e8", "#e8590c", "#2f9e44"]


def stacked(ax, y, parts, total, label, colors=None, fs=7):
    """One 100% bar: parts = [(name, count)]; labels inside when the segment is wide enough."""
    x = 0; colors = colors or CAT
    for i, (n, c) in enumerate(parts):
        w = c / total; ax.barh(y, w, left=x, height=.62, color=colors[i % len(colors)], edgecolor="white", linewidth=1.5)
        if w > .07: ax.text(x + w / 2, y, f"{n}\n{100 * w:.0f}%", ha="center", va="center", fontsize=fs, color="white", fontweight="bold")
        x += w
    ax.text(-.02, y, label, ha="right", va="center", fontsize=8, color=INK)


def avail(ax, y, name, built, potential, total, color, note=""):
    ax.barh(y, potential / total, height=.62, color=color, alpha=.25, edgecolor=color)
    ax.barh(y, built / total, height=.62, color=color)
    ax.text(-.02, y, name, ha="right", va="center", fontsize=8, color=INK)
    ax.text(max(potential, built) / total + .01, y, f"{built:,} built ({100 * built / total:.0f}%)" + (f", {potential:,} possible ({100 * potential / total:.0f}%)" if potential > built else "") + note,
            va="center", fontsize=7, color=MUTED)


def panel(ax, title, color):
    ax.set_xlim(0, 1); ax.set_xticks([]); ax.set_yticks([])
    for s in ("top", "right", "left", "bottom"): ax.spines[s].set_visible(False)
    ax.set_title(title, loc="left", fontsize=10, color=color, fontweight="bold")


def main():
    R = read_jsonl(MANIFEST); N = len(R)
    fig = plt.figure(figsize=(15, 12.5), dpi=120)
    gs = fig.add_gridspec(5, 1, height_ratios=[.62, .55, 1.25, 1.35, 1.05], hspace=.55)

    # ---- pipeline strip
    ax = fig.add_subplot(gs[0]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("Judge dataset pipeline: one natural sample (SVG + prompt) is the unit; every tag and pair keys on it", loc="left", fontsize=11, color=INK, fontweight="bold")
    boxes = [("0  sources", "RULER + ColorSVG\n~120.7k SVGs -> 64,283\nwith a prompt"), ("1  sample tagging", "colour, shape bin,\nsemantic category"),
             ("2  pair generation", "PairGenerator per kind:\nladder, policy, hard_edit,\nnoise, wrong_subject"), ("3  dataset mix", "base + extras by share,\ntag filter / shares,\nfixed val")]
    for i, (t, d) in enumerate(boxes):
        x = .01 + i * .25
        ax.add_patch(FancyBboxPatch((x, .05), .21, .85, boxstyle="round,pad=0.01,rounding_size=0.02", fc=STAGE[i] + "18", ec=STAGE[i], lw=1.4))
        ax.text(x + .105, .74, t, ha="center", fontsize=9.5, color=STAGE[i], fontweight="bold"); ax.text(x + .105, .36, d, ha="center", va="center", fontsize=8, color=INK)
        if i < 3: ax.add_patch(FancyArrowPatch((x + .215, .48), (x + .25, .48), arrowstyle="-|>", mutation_scale=12, color=MUTED))

    # ---- 0 sources
    ax = fig.add_subplot(gs[1]); panel(ax, f"0  Sources: {N:,} natural samples with a prompt", STAGE[0])
    c = Counter(r["dataset"] for r in R); stacked(ax, 0, [("RULER paper", c["paper"]), ("ColorSVG", c["colorsvg"])], N, "dataset", [CAT[0], CAT[1]], 8)
    ax.set_ylim(-.6, .6)

    # ---- 1 tags
    ax = fig.add_subplot(gs[2]); panel(ax, "1  Sample tags (share of the 64,283)", STAGE[1])
    col = Counter(r["colour"] for r in R); stacked(ax, 2, [(k, col[k]) for k in ("bw", "mono", "few", "multi")], N, "colour (non-grey colours)")
    sh = Counter(r["shape_bin"] for r in R); stacked(ax, 1, [(k, sh[k]) for k in ("1", "2-4", "5-9", "10-19", "20-39", "40+")], N, "shapes")
    se = Counter(r["semantic"] for r in R).most_common(); top = se[:6]; stacked(ax, 0, [(k.replace("_", " "), v) for k, v in top] + [("other 8", sum(v for _, v in se[6:]))], N, "semantic", fs=6.5)
    ax.text(1, -.62, f"semantic confident: {100 * sum(bool(r['semantic_confident']) for r in R) / N:.0f}%   |   bw is 92% RULER paper (colour and dataset confounded)",
            ha="right", fontsize=7, color=MUTED); ax.set_ylim(-.8, 2.5)

    # ---- 2 pair kinds
    ax = fig.add_subplot(gs[3]); panel(ax, "2  What each sample offers (share of the 64,283; light = possible, dark = built)", STAGE[2])
    ladder = sum(r["ladder"] for r in R); hn = sum(r["hard_negative"] for r in R); pp = sum(r["policy_pair"] for r in R)
    pk = lambda k: sum(bool(r["pairs"].get(k)) for r in R)
    editable = 45788 + 7224; conf = sum(bool(r["semantic_confident"]) for r in R)
    rows = [("ladder (series)", ladder, ladder, CAT[0], ""), ("hard negative (mining)", hn, hn, CAT[6], ""), ("policy pair", pp, pp, CAT[3], "  <- current base"),
            ("hard_edit", pk("hard_edit"), editable, CAT[4], "  (needs 27B, ~6 calls/sample)"), ("noise", pk("noise"), editable, CAT[5], ""),
            ("wrong_subject_matched", pk("wrong_subject_matched"), conf, CAT[2], "  (confident semantic)")]
    for i, (n, b, p, cl, note) in enumerate(rows[::-1]): avail(ax, i, n, b, p, N, cl, note)
    ax.set_ylim(-.6, len(rows) - .4)

    # ---- 3 training mix
    ax = fig.add_subplot(gs[4]); panel(ax, "3  Training mix (policy_contrast config): base = every policy_pair train series, extras = share of the base", STAGE[3])
    base = 6679; ex = {"hard_negative": 25960, "ladder_only": 6360}
    tot = base + ex["hard_negative"] + ex["ladder_only"]
    stacked(ax, 1, [("base policy_pair 6,679", base), ("hard_negative pool 25,960 (3.9x)", ex["hard_negative"]), ("ladder_only 6,360 (0.95x)", ex["ladder_only"])], tot,
            "train pool (39,000 series)", [CAT[3], CAT[6], CAT[0]])
    used = {"base": base, "+50% hn": 3340, "+25% lo": 1670}
    stacked(ax, 0, [(f"{k} {v:,}", v) for k, v in used.items()], sum(used.values()), "default run (11,689)", [CAT[3], CAT[6], CAT[0]])
    bc = Counter(r["colour"] for r in R if r["policy_pair"] and r["split"] == "train")
    ax.text(1, -.62, "fixed val 500 series (policy_pair 300, hard_negative 100, ladder_only 100); test 78 paper series (7 policy pairs)   |   base colour mix: "
            + ", ".join(f"{k} {100 * bc[k] / sum(bc.values()):.0f}%" for k in ("bw", "mono", "few", "multi")), ha="right", fontsize=7, color=MUTED)
    ax.set_ylim(-.8, 1.5)
    out = ROOT / "ruler/figures/dataset_summary.png"; fig.savefig(out, bbox_inches="tight", facecolor="white"); print(out)


if __name__ == "__main__":
    main()
