"""Contact sheet of generated pairs: for each pair kind, a few (positive, negative) examples with their metadata.

    PYTHONPATH=src .venv/bin/python scripts/dataset/3_dataset_mix/figure_pair_kinds.py [--kinds hard_edit noise ...] [--n 4] -> data/dataset/pair_kinds.png
"""
import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "src"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402
from svg_drawer.dataset.pairs import load_pairs  # noqa: E402
from svg_drawer.dataset.samples import DATASET_DIR, PAIRS_DIR  # noqa: E402


def caption(kind, m):
    if kind.startswith("hard_edit"): return f"{m['operator']} #{m['strength_index']}  P {m['p_natural']:.2f} -> {m['p_negative']:.2f}"
    if kind == "wrong_subject_matched": return f"{m['semantic']} vs {m['other_semantic']}"
    if kind == "policy": return "accepted vs rejected (27B)"
    return kind


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--kinds", nargs="*"); ap.add_argument("--n", type=int, default=4); ap.add_argument("--out", default=str(DATASET_DIR / "pair_kinds.png")); a = ap.parse_args()
    kinds = a.kinds or sorted(p.parent.name for p in PAIRS_DIR.glob("*/pairs.jsonl"))
    fig, axes = plt.subplots(len(kinds), 2 * a.n, figsize=(2 * a.n * 1.6, len(kinds) * 2.0), dpi=110, squeeze=False)
    for r, k in enumerate(kinds):
        P = load_pairs(k); ex = random.Random(0).sample(P, min(a.n, len(P)))
        for j in range(a.n):
            for side in (0, 1):
                ax = axes[r, 2 * j + side]; ax.set_xticks([]); ax.set_yticks([])
                if j >= len(ex): ax.axis("off"); continue
                p = ex[j]; ax.imshow(Image.open(ROOT / (p["positive"] if side == 0 else p["negative"])).convert("RGB"))
                for s in ax.spines.values(): s.set_edgecolor("#2f9e44" if side == 0 else "#e03131"); s.set_linewidth(2)
                if side == 1: ax.set_xlabel(caption(k, p["meta"]), fontsize=6.5, loc="right")
        axes[r, 0].set_ylabel(k, fontsize=9, rotation=0, ha="right", va="center")
    fig.suptitle("generated pairs: green = positive, red = negative", fontsize=10); fig.tight_layout(); fig.savefig(a.out, facecolor="white"); print(a.out)


if __name__ == "__main__":
    main()
