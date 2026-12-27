"""Figure of the judge dataset: pipeline natural SVG -> prompt -> ladder / policy drawings -> 27B -> policy pair, two real examples, and the funnel.

    PYTHONPATH=src .venv/bin/python scripts/dataset/3_dataset_mix/figure_policy_pairs.py [--pids pid1 pid2] -> ruler/figures/policy_pairs.png
"""
import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "src"))
from svg_drawer.dataset.mix.series import HARDNEG_DIR, level_kind, load_series  # noqa: E402

INK, MUTED, GRID = "#1f2328", "#59636e", "#d0d7de"
C_NAT, C_POL, C_27B, C_ACC, C_REJ = "#4c6ef5", "#868e96", "#7048e8", "#2f9e44", "#e03131"
FUNNEL = [  # (label, count, note)
    ("natural SVGs in the sources", 120737, "RULER paper 30,737 + ColorSVG train 90,000"),
    ("with a generated prompt (rubric)", 64283, "ColorSVG: 50% sent to the 27B, 11,214 failed"),
    ("with a ladder series", 39577, "24.7k prompts never got a ladder"),
    ("prompts with policy drawings", 39511, "mining ran only on ladder prompts"),
    ("policy drawings generated (drawings, not prompts)", 145942, "coarse_v1, ~3.7 per prompt"),
    ("policy drawings labelled by the 27B", 49095, "stopped at the first rejection, max 4"),
    ("prompts with an accepted drawing", 9997, "27B P(yes) >= .2"),
    ("prompts with accepted + rejected", 6986, "9,047 pairs; train 6,679 / val 300 / test 7"),
]


def box(ax, x, y, w, h, text, color, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015", fc=color + "1a", ec=color, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, wrap=True)


def arrow(ax, a, b, color=MUTED, text=None, dy=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color=color, lw=1.2))
    if text: ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + dy, text, ha="center", va="bottom", fontsize=7.5, color=MUTED)


def pipeline(ax):
    ax.set_xlim(-.01, 1.01); ax.set_ylim(-.12, 1); ax.axis("off")
    ax.set_title("How a policy pair is built (one prompt)", loc="left", fontsize=11, color=INK, fontweight="bold")
    box(ax, .00, .42, .13, .22, "natural SVG\n(RULER / ColorSVG)", C_NAT)
    box(ax, .17, .42, .14, .22, "prompt + rubric\nwritten from the SVG\n(27B / paper)", C_NAT)
    box(ax, .37, .74, .19, .2, "ladder (same prompt)\nwrong subject, noise, primitive,\nparts, finished = the SVG", C_NAT, 7.8)
    box(ax, .37, .14, .19, .22, "policy coarse_v1 draws\nthe prompt N times\n(never sees the SVG)", C_POL)
    box(ax, .60, .14, .14, .22, "27B: P(yes) on\nitem 1 (concept\nreadability)", C_27B)
    box(ax, .775, .30, .09, .16, "accepted\nP >= .2", C_ACC)
    box(ax, .775, .02, .09, .17, "rejected\nP < .2\n(hard negative)", C_REJ, 7.6)
    box(ax, .78, .7, .22, .24, "ladder terms\n(level_pair_rank, calibration,\npositive_floor, hard_negative_rank)", C_NAT, 7.6)
    box(ax, .89, .12, .11, .26, "policy pair\n(accepted, rejected)\n-> style_matched\n_contrast", C_27B, 7.4)
    arrow(ax, (.13, .53), (.17, .53)); arrow(ax, (.31, .58), (.37, .82)); arrow(ax, (.31, .48), (.37, .27))
    arrow(ax, (.56, .25), (.60, .25)); arrow(ax, (.74, .29), (.775, .38)); arrow(ax, (.74, .21), (.775, .1))
    arrow(ax, (.56, .84), (.78, .82)); arrow(ax, (.865, .38), (.89, .3)); arrow(ax, (.865, .1), (.89, .2))
    ax.text(.37, -.09, "same prompt, same policy, same style: only the content separates accepted from rejected", fontsize=7.8, color=MUTED, style="italic")


def thumb(ax, path, title, color, sub=""):
    ax.imshow(Image.open(path).convert("RGB")); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_edgecolor(color); s.set_linewidth(2)
    ax.set_title(title, fontsize=7.5, color=INK, pad=2); ax.set_xlabel(sub, fontsize=7, color=MUTED, labelpad=2)


def example(fig, gs_row, s, hn):
    kinds = {}
    for i, l in enumerate(s.levels): kinds.setdefault(level_kind(l, s.top), i)
    cells = [(s.images[kinds["finished"]], "natural SVG (finished)", C_NAT, "ladder top"),
             (s.images[kinds["part"]], "build-up part", C_NAT, "ladder"),
             (s.images[kinds["noise"]], "noise", C_NAT, "ladder"),
             (s.images[kinds["wrong_subject"]], "wrong subject", C_NAT, "other prompt's SVG")]
    cells += [(p, f"policy: accepted", C_ACC, "27B P >= .2") for p in s.policy_positives[:2]]
    cells += [(HARDNEG_DIR / hn["path"], "policy: rejected", C_REJ, f"27B P = {hn['p27']:.2f}, old judge {hn['p08']:.2f}")]
    axs = [fig.add_subplot(gs_row[i]) for i in range(len(cells))]
    for ax, (p, t, c, sub) in zip(axs, cells): thumb(ax, p, t, c, sub)
    axs[0].text(0, 1.32, f"{s.dataset}: \"" + textwrap.shorten(s.rubric["instruction"], 120) + "\"", transform=axs[0].transAxes, fontsize=8.5, color=INK)


def funnel(ax):
    labels = [f for f, _, _ in FUNNEL][::-1]; vals = [v for _, v, _ in FUNNEL][::-1]; notes = [n for _, _, n in FUNNEL][::-1]
    cols = [C_27B if "27B" in l or "accepted" in l else C_POL if "policy" in l else C_NAT for l in labels]
    ax.barh(range(len(vals)), vals, color=cols, height=.62)
    for i, (v, n) in enumerate(zip(vals, notes)): ax.text(v + 1500, i, f"{v:,}  ({n})", va="center", fontsize=7.6, color=INK)
    ax.set_yticks(range(len(vals))); ax.set_yticklabels(labels, fontsize=8, color=INK); ax.set_xlim(0, 260000)
    ax.xaxis.grid(True, color=GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(axis="x", labelsize=7, colors=MUTED)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_title("Where the volume goes (counts)", loc="left", fontsize=11, color=INK, fontweight="bold")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pids", nargs="*", default=["001e57596f1e9dfcb0f69d32222c7ddf", "csvg_60827"])
    ap.add_argument("--out", default=str(ROOT / "ruler/figures/policy_pairs.png")); a = ap.parse_args()
    tr, te = load_series(3, True, True); S = {s.pid: s for s in tr + te}
    H = {h["pid"]: h for h in map(json.loads, (HARDNEG_DIR / "hardneg.jsonl").open())}
    fig = plt.figure(figsize=(13, 13), dpi=130)
    gs = fig.add_gridspec(4, 1, height_ratios=[1.1, .8, .8, 1.25], hspace=.42)
    pipeline(fig.add_subplot(gs[0]))
    for k, pid in enumerate(a.pids[:2]):
        row = gs[1 + k].subgridspec(1, 7, wspace=.08); example(fig, row, S[pid], H[pid])
    funnel(fig.add_subplot(gs[3]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); fig.savefig(a.out, bbox_inches="tight", facecolor="white"); print(a.out)


if __name__ == "__main__":
    main()
