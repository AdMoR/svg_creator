"""Stage 1: tag every natural sample (64,283 SVGs with a prompt).

visual   : number of shapes, distinct colours (non-grey), black-and-white / one colour / 2-4 / 5+, shape bin (svg_drawer.dataset.tagging.visual)
semantic : 14 categories (person, animal, plant, food_drink, building, vehicle, device, tool_object, clothing, sport_game, sign_symbol,
           nature_weather, shape_pattern, scene), zero-shot with the local MiniLM sentence model (svg_drawer.dataset.tagging.semantic)

    PYTHONPATH=src .venv/bin/python scripts/dataset/1_sample_tagging/tag_samples.py [--limit N] [--device cuda]
-> data/dataset/tags.jsonl, data/dataset/tagging_histograms.png (the histograms the bins were chosen from), counts printed
"""
import argparse
import collections
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from svg_drawer.dataset.samples import DATASET_DIR, TAGS_FILE, load_samples, write_jsonl  # noqa: E402
from svg_drawer.dataset.tagging.visual import BINS, visual_tags  # noqa: E402


def histograms(rows, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import numpy as np
    C = {"paper": "#4c6ef5", "colorsvg": "#f08c00"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), dpi=120)
    for ds in ("paper", "colorsvg"):
        R = [r for r in rows if r["dataset"] == ds and r.get("parse_ok")]
        sh = np.minimum([r["n_shapes"] for r in R], 60); ng = np.minimum([r["n_non_grey"] for r in R], 12)
        ax[0].hist(sh, bins=np.arange(.5, 61.5), alpha=.55, color=C[ds], label=ds); ax[1].hist(ng, bins=np.arange(-.5, 13.5), alpha=.55, color=C[ds], label=ds)
    for ub, _ in BINS["shapes"][:-1]: ax[0].axvline(ub + .5, color="#1f2328", lw=.8, ls="--")
    for x in (.5, 1.5, 4.5): ax[1].axvline(x, color="#1f2328", lw=.8, ls="--")
    ax[0].set_title("shapes per SVG (60 = 60+), dashed = bins", fontsize=9); ax[1].set_title("distinct non-grey colours (12 = 12+), dashed = classes", fontsize=9)
    sem = collections.Counter(r["semantic"] for r in rows); conf = collections.Counter(r["semantic"] for r in rows if r["semantic_confident"])
    names = [k for k, _ in sem.most_common()]
    ax[2].barh(names[::-1], [sem[k] for k in names[::-1]], color="#ced4da", label="all"); ax[2].barh(names[::-1], [conf[k] for k in names[::-1]], color="#7048e8", label="confident")
    ax[2].set_title("semantic category", fontsize=9); ax[2].tick_params(labelsize=7)
    for a in ax: a.legend(fontsize=7); [a.spines[s].set_visible(False) for s in ("top", "right")]
    fig.tight_layout(); fig.savefig(out, facecolor="white"); print(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--device", default="cpu"); a = ap.parse_args()
    from svg_drawer.dataset.tagging.semantic import SemanticTagger
    S = load_samples(a.limit); print(f"{len(S)} samples", flush=True)
    sem = SemanticTagger(a.device).tag([s.concept for s in S], [s.instruction for s in S])
    rows = [{"id": s.id, "dataset": s.dataset, "split": s.split, "concept": s.concept, **visual_tags(s.svg), **t} for s, t in zip(S, sem)]
    write_jsonl(TAGS_FILE, rows); print(f"-> {TAGS_FILE}")
    for k in ("colour", "shape_bin", "semantic", "semantic_confident"):
        print(k, dict(collections.Counter(r.get(k) for r in rows).most_common()))
    histograms(rows, DATASET_DIR / "tagging_histograms.png")


if __name__ == "__main__":
    main()
