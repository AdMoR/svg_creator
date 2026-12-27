"""Natural samples: one human-made SVG with its prompt (instruction + rubric). The 64,283 samples of RULER (paper) and ColorSVG that have a rubric.

Every later stage keys on `Sample.id`: tags (1_sample_tagging), pairs (2_pair_generation), mix (3_dataset_mix).
"""
from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from svg_drawer.common.config import ROOT

DRAWING_FILES = ["data/ruler/full/drawings.jsonl", "data/ruler/series/extra.jsonl", "data/ruler/series/extra10k.jsonl",
                 "data/ruler/series/extra_rest.jsonl", "data/ruler/csvg/drawings.jsonl"]
DATASET_DIR = ROOT / "data/dataset"          # outputs of the dataset pipeline (tags, pairs, manifest)
TAGS_FILE = DATASET_DIR / "tags.jsonl"
PAIRS_DIR = DATASET_DIR / "pairs"


@dataclass
class Sample:
    id: str
    dataset: str            # paper / colorsvg
    source: str             # icon / illustration / colorsvg
    split: str              # train / test
    instruction: str
    items: list             # rubric items; items[0] = concept readability
    svg: str
    category: str = ""      # ColorSVG category (empty for paper)
    extra: dict = field(default_factory=dict)

    @property
    def rubric(self) -> dict: return {"instruction": self.instruction, "items": self.items}

    @cached_property
    def concept(self) -> str:
        """What the drawing shows, in a few words: ColorSVG category, else the item-1 title without 'Concept Readability' / 'Recognition'."""
        if self.category: return self.category
        t = (self.items[0].get("title", "") if self.items else "") or self.instruction
        for w in ("Concept Readability", "Readability", "Recognition", "Recognizability", "Concept", "Identification"): t = t.replace(w, "")
        return t.strip(" -:") or self.instruction


def _items(v):
    if isinstance(v, list): return v
    try: return json.loads(v)
    except Exception: return ast.literal_eval(v)


def load_samples(limit: int = 0) -> list[Sample]:
    out, seen = [], set()
    for f in DRAWING_FILES:
        p = ROOT / f
        if not p.exists(): continue
        for line in p.open():
            r = json.loads(line)
            if r["id"] in seen: continue
            seen.add(r["id"])
            out.append(Sample(r["id"], "colorsvg" if r["id"].startswith("csvg_") else "paper", r.get("source", ""), r.get("split", "train"),
                              r["instruction"], _items(r["items"]), r["svg"], r.get("category", "")))
            if limit and len(out) >= limit: return out
    return out


def read_jsonl(path: Path) -> list[dict]: return [json.loads(l) for l in path.open()] if path.exists() else []


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text("".join(json.dumps(r) + "\n" for r in rows))
