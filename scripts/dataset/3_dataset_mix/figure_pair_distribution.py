"""Current dataset distribution by type of pair building: how many samples / pairs each pair type has, and how each type is spread over the
dataset, colour, shape and semantic tags (compared with all 64,283 natural samples).

Pair types counted (one pair = natural / better image vs a worse image of the same prompt):
  ladder: wrong subject, noise, primitive, build-up part (each vs the finished drawing)   from data/ruler/series3
  hard negative (mining)                                                                  data/ruler/hardneg/hardneg.jsonl
  policy pair                                                                             data/dataset/pairs/policy
  generated kinds (hard_edit, noise, wrong_subject_matched, ...)                          data/dataset/pairs/<kind>

    PYTHONPATH=src .venv/bin/python scripts/dataset/3_dataset_mix/figure_pair_distribution.py -> ruler/figures/pair_distribution.png (+ table printed)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "src"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from svg_drawer.dataset.mix.manifest import MANIFEST  # noqa: E402
from svg_drawer.dataset.samples import PAIRS_DIR, read_jsonl  # noqa: E402

INK, MUTED = "#1f2328", "#59636e"
GROUPS = [("dataset", ["paper", "colorsvg"]), ("colour", ["bw", "mono", "few", "multi"]), ("shape_bin", ["1", "2-4", "5-9", "10-19", "20-39", "40+"]),
          ("semantic", ["tool_object", "food_drink", "nature_weather", "animal", "sign_symbol", "shape_pattern", "device", "clothing", "vehicle", "plant",
                        "sport_game", "building", "person", "scene"])]
LEVEL_TYPE = {-4: "ladder: wrong subject", -3: "ladder: wrong subject", -2: "ladder: noise", -1: "ladder: noise", 0: "ladder: primitive"}


def pair_counts():
    """type -> {sample id: number of pairs}"""
    T = defaultdict(Counter)
    for s in read_jsonl(ROOT / "data/ruler/series3/series.jsonl"):
        if "levels" not in s or s.get("n_pos", 0) < 2: continue
        top = max(l["level"] for l in s["levels"])
        for l in s["levels"]:
            if l["level"] != top: T[LEVEL_TYPE.get(l["level"], "ladder: build-up part")][s["pid"]] += 1
    for h in read_jsonl(ROOT / "data/ruler/hardneg/hardneg.jsonl"):
        if h.get("path"): T["hard negative (mining)"][h["pid"]] += 1
    for d in sorted(PAIRS_DIR.glob("*/pairs.jsonl")):
        name = "policy pair" if d.parent.name == "policy" else f"generated: {d.parent.name}"
        for r in read_jsonl(d): T[name][r["sample_id"]] += 1
    order = ["ladder: build-up part", "ladder: wrong subject", "ladder: noise", "ladder: primitive", "hard negative (mining)", "policy pair"]
    return {k: T[k] for k in order + sorted(k for k in T if k not in order)}


def main():
    R = {r["id"]: r for r in read_jsonl(MANIFEST)}; N = len(R); T = pair_counts()
    T = {**T, "generated: hard_edit": T.get("generated: hard_edit", Counter())}
    types = list(T)
    cols = [(g, v) for g, vals in GROUPS for v in vals]
    ref = np.array([sum(R[i][g] == v for i in R) / N for g, v in cols])
    M = np.zeros((len(types), len(cols))); n_s = []; n_p = []
    for a, t in enumerate(types):
        ids = [i for i in T[t] if i in R]; n_s.append(len(ids)); n_p.append(sum(T[t].values()))
        if ids: M[a] = [sum(R[i][g] == v for i in ids) / len(ids) for g, v in cols]

    print("| pair type | samples | share of 64,283 | pairs |\n|---|---|---|---|")
    for t, s, p in zip(types, n_s, n_p): print(f"| {t} | {s:,} | {100 * s / N:.0f}% | {p:,} |")

    fig = plt.figure(figsize=(17, 1.3 + .42 * (len(types) + 1) * 2 + 2.4), dpi=120)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 3.6], height_ratios=[1, 1], hspace=.35, wspace=.62)
    # ---- left: samples per type
    ax = fig.add_subplot(gs[:, 0]); y = np.arange(len(types))[::-1]
    built = [s > 0 for s in n_s]
    ax.barh(y, [s / N for s in n_s], color=["#4c6ef5" if t.startswith("ladder") else "#868e96" if "mining" in t else "#ae3ec9" if "policy" in t else "#e8590c" for t in types], height=.6)
    for yy, t, s, p in zip(y, types, n_s, n_p):
        ax.text(s / N + .01, yy, f"{100 * s / N:.0f}%  ({s:,})\n{p:,} pairs" if s else "not built yet (needs 27B)", va="center", fontsize=7, color=INK if s else MUTED)
    ax.set_yticks(y); ax.set_yticklabels(types, fontsize=8); ax.set_xlim(0, 1.0); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"], fontsize=7)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_title("samples with this pair type\n(share of the 64,283 natural samples)", fontsize=9, color=INK, loc="left")

    # ---- right top: composition of each type (share within the type)
    lab = lambda t, n: f"{t} (pilot, n={n})" if n < 1000 else t
    rows = ["all 64,283 samples"] + [lab(t, n) for t, b, n in zip(types, built, n_s) if b]; A = np.vstack([ref, M[[i for i, b in enumerate(built) if b]]])
    ax = fig.add_subplot(gs[0, 1]); im = ax.imshow(A, cmap="Blues", aspect="auto", vmin=0, vmax=max(.6, A.max()))
    for i in range(A.shape[0]):
        for j in range(A.shape[1]): ax.text(j, i, f"{100 * A[i, j]:.0f}", ha="center", va="center", fontsize=6.5, color="white" if A[i, j] > .4 else INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=8); ax.set_xticks(range(len(cols))); ax.set_xticklabels([v.replace("_", " ") for _, v in cols], fontsize=7, rotation=45, ha="right")
    ax.set_title("composition: % of each pair type's samples in each tag value (rows sum to 100 within each tag group)", fontsize=9, color=INK, loc="left")
    # ---- right bottom: over / under representation vs all samples
    D = (A[1:] - A[0]) * 100; ax2 = fig.add_subplot(gs[1, 1]); lim = max(10, np.abs(D).max())
    ax2.imshow(D, cmap="RdBu", aspect="auto", vmin=-lim, vmax=lim)
    for i in range(D.shape[0]):
        for j in range(D.shape[1]): ax2.text(j, i, f"{D[i, j]:+.0f}", ha="center", va="center", fontsize=6.5, color="white" if abs(D[i, j]) > .6 * lim else INK)
    ax2.set_yticks(range(len(rows) - 1)); ax2.set_yticklabels(rows[1:], fontsize=8); ax2.set_xticks(range(len(cols))); ax2.set_xticklabels([v.replace("_", " ") for _, v in cols], fontsize=7, rotation=45, ha="right")
    ax2.set_title("skew: percentage points vs all samples (blue = over-represented, red = under-represented)", fontsize=9, color=INK, loc="left")
    for a in (ax, ax2):
        x = 0
        for g, vals in GROUPS[:-1]: x += len(vals); a.axvline(x - .5, color="white", lw=3)
    fig.suptitle("Current dataset distribution by type of pair building", fontsize=12, color=INK, fontweight="bold", x=.02, ha="left")
    out = ROOT / "ruler/figures/pair_distribution.png"; fig.savefig(out, bbox_inches="tight", facecolor="white"); print(out)


if __name__ == "__main__":
    main()
