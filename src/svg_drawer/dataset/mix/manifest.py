"""Manifest: one row per natural sample with its tags and what every stage produced for it (ladder, hard negative, policy pair, extra pair kinds).
It is the table a future mix selects from (by tag and by available pair kinds), and the source of the counts in the dataset report.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

from svg_drawer.common.config import ROOT

from ..samples import DATASET_DIR, PAIRS_DIR, load_samples, read_jsonl, write_jsonl

MANIFEST = DATASET_DIR / "manifest.jsonl"
SERIES_FILE = ROOT / "data/ruler/series3/series.jsonl"
HARDNEG_FILE = ROOT / "data/ruler/hardneg/hardneg.jsonl"
POLICY_FILE = ROOT / "data/ruler/hardneg/policy_accepted.jsonl"
TAG_KEYS = ("colour", "shape_bin", "semantic", "semantic_confident")


def build_manifest() -> list[dict]:
    S = load_samples(); tags = {r["id"]: r for r in read_jsonl(DATASET_DIR / "tags.jsonl")}
    ladder = {r["pid"] for r in read_jsonl(SERIES_FILE) if "levels" in r and r.get("n_pos", 0) >= 2}
    hard = {r["pid"] for r in read_jsonl(HARDNEG_FILE) if r.get("path")}
    pol = {r["pid"]: r for r in read_jsonl(POLICY_FILE)}
    kinds = defaultdict(Counter)
    for d in sorted(PAIRS_DIR.glob("*/pairs.jsonl")):
        for r in read_jsonl(d): kinds[d.parent.name][r["sample_id"]] += 1
    rows = []
    for s in S:
        t = tags.get(s.id, {}); p = pol.get(s.id, {})
        rows.append({"id": s.id, "dataset": s.dataset, "split": s.split, "concept": s.concept, **{k: t.get(k) for k in TAG_KEYS},
                     "ladder": s.id in ladder, "hard_negative": s.id in hard or bool(p.get("hard_negative")), "policy_accepted": len(p.get("accepted", [])),
                     "policy_pair": bool(p.get("accepted")) and bool(p.get("hard_negative")), "pairs": {k: c[s.id] for k, c in kinds.items() if c[s.id]}})
    write_jsonl(MANIFEST, rows); return rows


def report(rows: list[dict]) -> str:
    kinds = sorted({k for r in rows for k in r["pairs"]})
    cols = ["samples", "ladder", "hard_negative", "policy_pair"] + kinds

    def line(name, R): return f"| {name} | " + " | ".join(f"{v:,}" for v in [len(R), sum(r['ladder'] for r in R), sum(r['hard_negative'] for r in R), sum(r['policy_pair'] for r in R)]
                                                           + [sum(bool(r['pairs'].get(k)) for r in R) for k in kinds]) + " |"
    out = []
    for key in ("dataset", "colour", "shape_bin", "semantic"):
        vals = sorted({r[key] for r in rows if r[key] is not None}, key=lambda v: (-sum(r[key] == v for r in rows)))
        out += [f"\n### by {key}\n", "| " + key + " | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
        out += [line(str(v), [r for r in rows if r[key] == v]) for v in vals]
    out += ["", line("**all**", rows)]
    return "\n".join(out)
