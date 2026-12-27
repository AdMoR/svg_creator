"""Inventory of every pair dataset, and blank-image scan.

Sets: "multi-shape" = samples with a ladder (edits of the natural SVG); "single-shape" = ladder-less single-shape samples (wrong_subject_single).
Pair counts per type and split (train / val (frozen) / test); an image is blank when < BLANK of its pixels differ from white (128 px render).
Writes data/dataset/pair_inventory.json and data/dataset/blank_images.txt (one path per line, relative to ROOT); prints a markdown table.

    PYTHONPATH=src .venv/bin/python scripts/dataset/3_dataset_mix/pair_inventory.py [--procs 12]
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from svg_drawer.dataset.samples import PAIRS_DIR, read_jsonl  # noqa: E402

SERIES = ROOT / "data/ruler/series3"; HARDNEG = ROOT / "data/ruler/hardneg"; VAL_FILE = ROOT / "data/dataset/val_series.json"
BLANK = .002   # share of non-white pixels under which an image counts as blank
LEVEL = {-4: "ladder: wrong subject", -3: "ladder: wrong subject", -2: "ladder: noise", -1: "ladder: noise", 0: "ladder: primitive"}


def ink(path):
    try:
        a = np.asarray(Image.open(path).convert("RGB").resize((128, 128)), np.int16)
        return float((np.abs(a - 255).sum(-1) > 30).mean())   # colour-aware: light fills (pale yellow) count as ink
    except Exception:
        return -1.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=12); a = ap.parse_args()
    val = {p for v in json.loads(VAL_FILE.read_text())["pids"].values() for p in v} if VAL_FILE.exists() else set()
    split = lambda pid, sp: "test" if sp == "test" else "val" if pid in val else "train"
    pairs = []   # (type, set, split, positive, negative)
    for s in read_jsonl(SERIES / "series.jsonl"):
        if "levels" not in s or s.get("n_pos", 0) < 2: continue
        top = max(l["level"] for l in s["levels"]); P = {l["level"]: SERIES / "png" / l["path"] for l in s["levels"]}; sp = split(s["pid"], s["split"])
        for lv, p in P.items():
            if lv != top: pairs.append((LEVEL.get(lv, "ladder: build-up part"), "multi-shape", sp, P[top], p))
    hn = {h["pid"]: h for h in read_jsonl(HARDNEG / "hardneg.jsonl") if h.get("path")}
    ladder = {s["pid"]: s for s in read_jsonl(SERIES / "series.jsonl") if "levels" in s and s.get("n_pos", 0) >= 2}
    for pid, h in hn.items():
        if pid in ladder:
            s = ladder[pid]; top = max(s["levels"], key=lambda l: l["level"])
            pairs.append(("hard negative (mining)", "multi-shape", split(pid, s["split"]), SERIES / "png" / top["path"], HARDNEG / h["path"]))
    for d in sorted(PAIRS_DIR.glob("*/pairs.jsonl")):
        kind = d.parent.name; st = "single-shape" if kind == "wrong_subject_single" else "multi-shape"
        for r in read_jsonl(d):
            pairs.append((("policy pair" if kind == "policy" else f"generated: {kind}"), st, split(r["sample_id"], r["split"]), ROOT / r["positive"], ROOT / r["negative"]))

    imgs = sorted({str(p) for t in pairs for p in t[3:]})
    with ProcessPoolExecutor(a.procs) as ex: I = dict(zip(imgs, ex.map(ink, imgs, chunksize=256)))
    blank = {p for p, v in I.items() if v < BLANK}
    (ROOT / "data/dataset/blank_images.txt").write_text("".join(str(Path(p).relative_to(ROOT)) + "\n" for p in sorted(blank)))

    T = defaultdict(Counter); B = Counter(); BP = Counter(); S = defaultdict(set)
    for t, st, sp, pos, neg in pairs:
        T[(t, st)][sp] += 1; S[(t, st)].add(str(pos))
        if str(neg) in blank: B[(t, st)] += 1
        if str(pos) in blank: BP[(t, st)] += 1
    out = []
    print("| set | pair type | train | val | test | total | blank negatives | blank positives |\n|---|---|---|---|---|---|---|---|")
    for (t, st), c in sorted(T.items(), key=lambda x: (x[0][1] != "multi-shape", x[0][0])):
        tot = sum(c.values()); out.append({"set": st, "type": t, **c, "total": tot, "blank_negatives": B[(t, st)], "blank_positives": BP[(t, st)]})
        print(f"| {st} | {t} | {c['train']:,} | {c['val']:,} | {c['test']:,} | {tot:,} | {B[(t, st)]:,} | {BP[(t, st)]:,} |")
    print(f"\nimages scanned {len(I):,}, blank {len(blank):,}, unreadable {sum(v < 0 for v in I.values())}")
    (ROOT / "data/dataset/pair_inventory.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
