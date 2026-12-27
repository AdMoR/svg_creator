"""Stage 3 of the dataset pipeline: training series, strata, tags, extra pair kinds, and the train / val mix.

Consumed by the judge experiment framework (svg_drawer.judge.experiment). Tags come from 1_sample_tagging (data/dataset/tags.jsonl), extra pair
kinds from 2_pair_generation (data/dataset/pairs/<kind>/pairs.jsonl).

Series (a "ladder"): images of one drawing task in ascending quality order, with integer levels
    -5 hard negative (a policy drawing the old 0.8B judge accepted and Qwen 27B rejects), optional, always first
    -4 / -3 wrong subject (complete / half built), -2 / -1 noise, 0 primitive form, +1 .. +P real build-up parts (+P = finished drawing).
Built by scripts/dataset/2_pair_generation/ladder/ruler_series2.py -> ruler_series3.py -> ruler_hardneg.py (data/ruler/series3, data/ruler/hardneg).

Policy pair: besides its hard negative (a policy drawing 27B rejected, P < .2), a series may carry `policy_positives`, drawings of the same policy for
the same prompt that 27B accepted (P >= .2), recovered from the mining by scripts/dataset/2_pair_generation/build_policy_pairs.py. Same prompt, same policy, same style:
the only thing separating the two sides is the content. 6,979 train series and 7 test series have both sides.

Strata (STRATA): policy_pair / hard_negative / ladder_only. Validation is fixed per stratum; the train set is the policy_pair base plus extra strata
sized as a share of the base (DataConfig.extra), see make_splits.

Tags (Series.tags): colour, shape_bin, semantic, ... per sample; `DataConfig.tag_filter` keeps only some values, `DataConfig.base_tag_shares`
re-weights the base by one tag (e.g. {colour: {bw: .3, multi: .7}}), read in the same fixed order so smaller shares stay prefixes.
Extra pairs (Series.pairs): kind -> [(positive path, negative path)] for the kinds listed in `DataConfig.pair_kinds` (hard_edit, noise,
wrong_subject_matched, ...), used by the `pair_contrast:<kind>` loss terms.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from svg_drawer.common.config import ROOT

from ..samples import DATASET_DIR, PAIRS_DIR, TAGS_FILE

SERIES_DIR = ROOT / "data/ruler/series3"
HARDNEG_DIR = ROOT / "data/ruler/hardneg"
POLICY_FILE = HARDNEG_DIR / "policy_accepted.jsonl"
DRAWING_FILES = ["data/ruler/full/drawings.jsonl", "data/ruler/series/extra.jsonl", "data/ruler/series/extra10k.jsonl", "data/ruler/series/extra_rest.jsonl", "data/ruler/csvg/drawings.jsonl"]

LEVEL_NAMES = {-5: "hard_negative", -4: "wrong_subject", -3: "wrong_subject", -2: "noise", -1: "noise", 0: "primitive"}


def level_kind(level: int, top: int) -> str:
    return LEVEL_NAMES.get(level, "finished" if level == top else "part")


@dataclass
class TargetLadder:
    """Target P(yes) per level: negatives only capped (no pull below `negative_cap`), positives linear from `primitive` (level 0) to `finished` (level +P)."""
    primitive: float = .10
    finished: float = .90
    negative_cap: float = .15

    def target(self, level: int, top: int) -> float:
        if level < 0: return self.negative_cap * .5
        return self.primitive + (self.finished - self.primitive) * level / top


@dataclass
class Series:
    pid: str
    split: str
    source: str                 # noise source of the series (other / synthetic / blob)
    levels: list[int]
    images: list                # Path or BytesIO per level, ascending level
    rubric: dict                # {"instruction": ..., "items": [{title, description, guide}, ...]}
    dataset: str = "paper"      # paper (RULER) / colorsvg
    policy_positives: list = field(default_factory=list)   # policy drawings 27B accepted for this prompt (Paths)
    tags: dict = field(default_factory=dict)                # 1_sample_tagging: colour, shape_bin, semantic, ...
    pairs: dict = field(default_factory=dict)               # 2_pair_generation: kind -> [(positive Path, negative Path)]

    @property
    def top(self) -> int: return max(self.levels)

    @property
    def has_hard_negative(self) -> bool: return self.levels[0] == -5

    @property
    def ladder_idx(self) -> list[int]:
        """Indices in the strict order (everything but the hard negative)."""
        return list(range(1 if self.has_hard_negative else 0, len(self.levels)))

    @property
    def positive_idx(self) -> list[int]: return [i for i, l in enumerate(self.levels) if l >= 0]

    @property
    def has_policy_pair(self) -> bool: return self.has_hard_negative and bool(self.policy_positives)

    def idx(self, *levels: int) -> list[int]: return [i for i, l in enumerate(self.levels) if l in levels]

    def subset(self, keep: list[int]) -> "Series":
        return Series(self.pid, self.split, self.source, [self.levels[i] for i in keep], [self.images[i] for i in keep], self.rubric, self.dataset, self.policy_positives, self.tags, self.pairs)


def load_tags() -> dict[str, dict]: return {r["id"]: r for r in map(json.loads, TAGS_FILE.open())} if TAGS_FILE.exists() else {}


def load_pair_kind(kind: str) -> dict[str, list[tuple[Path, Path]]]:
    f = PAIRS_DIR / kind / "pairs.jsonl"
    if not f.exists(): raise FileNotFoundError(f"pairs of kind '{kind}' not generated: run scripts/dataset/2_pair_generation/generate_pairs.py --kind {kind}")
    out: dict[str, list] = {}
    for r in map(json.loads, f.open()): out.setdefault(r["sample_id"], []).append((ROOT / r["positive"], ROOT / r["negative"]))
    return out


def load_series(min_positive: int = 2, with_hard_negatives: bool = True, with_policy_positives: bool = True, pair_kinds=()) -> tuple[list[Series], list[Series]]:
    """All built series -> (train split, test split). Same content and order as scripts/judge/ruler_train_listwise4.load()."""
    rubrics = {r["id"]: {"instruction": r["instruction"], "items": r["items"]} for f in DRAWING_FILES if (ROOT / f).exists() for r in map(json.loads, open(ROOT / f))}
    hard = {h["pid"]: h for h in map(json.loads, open(HARDNEG_DIR / "hardneg.jsonl")) if h.get("path")} if with_hard_negatives else {}
    pol = {r["pid"]: r for r in map(json.loads, open(POLICY_FILE))} if POLICY_FILE.exists() else {}
    acc = {p: [HARDNEG_DIR / x for x in r["accepted"]] for p, r in pol.items()} if with_policy_positives else {}
    if with_hard_negatives:   # a policy drawing 27B rejected, found by build_policy_pairs.py score, stands in where the mining found no hard negative
        for p, r in pol.items():
            if p not in hard and r.get("hard_negative"): hard[p] = {"path": r["hard_negative"]}
    tags = load_tags(); kinds = {k: load_pair_kind(k) for k in pair_kinds}
    out = []
    for s in map(json.loads, open(SERIES_DIR / "series.jsonl")):
        if "levels" not in s or s["n_pos"] < min_positive: continue
        lv = [l["level"] for l in s["levels"]]; imgs = [SERIES_DIR / "png" / l["path"] for l in s["levels"]]
        h = hard.get(s["pid"])
        if h: lv, imgs = [-5] + lv, [HARDNEG_DIR / h["path"]] + imgs
        out.append(Series(s["pid"], s["split"], s["source"], lv, imgs, rubrics[s["pid"]], "colorsvg" if s["pid"].startswith("csvg_") else "paper", acc.get(s["pid"], []),
                          tags.get(s["pid"], {}), {k: v[s["pid"]] for k, v in kinds.items() if s["pid"] in v}))
    return [s for s in out if s.split == "train"], [s for s in out if s.split == "test"]


STRATA = {   # mutually exclusive; which pair-based loss terms a series can feed
    "policy_pair": lambda s: s.has_policy_pair,                                   # style_matched_contrast + hard_negative_rank + ladder terms
    "hard_negative": lambda s: s.has_hard_negative and not s.has_policy_pair,     # hard_negative_rank + ladder terms
    "ladder_only": lambda s: not s.has_hard_negative,                             # ladder terms only
}


def stratum(s: "Series") -> str: return next(k for k, f in STRATA.items() if f(s))


@dataclass
class DataConfig:
    # ---- held-out validation: fixed per stratum, identical for every run (independent of the train mix and of the seed)
    val_per_stratum: dict = field(default_factory=lambda: {"policy_pair": 300, "hard_negative": 100, "ladder_only": 100})
    n_test: int = 0                     # 0 = every test series (78 paper series; only 7 with a policy pair)
    # ---- train set. Base mode (extra is a dict): base = base_fraction x all policy_pair train series; each extra stratum adds
    #      round(share x base size) series. Every stratum is read in one fixed order, so a smaller share is a prefix of a larger one
    #      (runs differ only by the series they add). Legacy mode (extra: null): n_train series drawn from the whole pool with colorsvg_fraction.
    extra: dict | None = None           # e.g. {hard_negative: .5, ladder_only: .25} = +50 % and +25 % of the base volume
    base_fraction: float = 1.0          # share of the policy_pair pool used as base (pilots); ratios of the extras follow the base size
    n_train: int = 500                  # legacy mode only; 0 = every remaining train series
    colorsvg_fraction: float | None = .75   # legacy mode only; base mode keeps each stratum's natural ColorSVG share
    min_positive_levels: int = 2       # build-up steps a ladder needs (2: every pair is useful; was 3 before 2026-12-27)
    hard_negatives: bool = True
    policy_positives: bool = True       # attach the 27B-accepted policy drawings (policy pairs)
    policy_positives_per_series: int = 1   # accepted policy drawings scored per series per training pass (style_matched_contrast samples)
    pair_kinds: list = field(default_factory=list)   # extra pair kinds to attach (data/dataset/pairs/<kind>), for pair_contrast:<kind>
    tag_filter: dict | None = None      # keep only these tag values in train / val, e.g. {semantic_confident: [true], colour: [bw, mono]}
    base_tag_shares: dict | None = None # re-weight the base by ONE tag, e.g. {colour: {bw: .3, multi: .7}} (shares normalised)
    # level sampling: each non-finished image of a training series is kept with the probability of its kind (finished always kept)
    keep_hard_negative: float = 1.
    keep_wrong_subject: float = 1.
    keep_noise: float = 1.
    keep_primitive: float = 1.
    keep_part: float = 1.
    targets: TargetLadder = field(default_factory=TargetLadder)
    gate_limit: int = 0                 # smoke tests: max drawings per gate half


@dataclass
class Splits:
    train: list[Series]
    val: list[Series]
    test: list[Series]

    def stats(self) -> dict:
        def one(S): return {"series": len(S), "images": sum(len(s.levels) for s in S), "colorsvg": sum(s.dataset == "colorsvg" for s in S),
                            "policy_pairs": sum(len(s.policy_positives) for s in S if s.has_policy_pair), "strata": {k: sum(stratum(s) == k for s in S) for k in STRATA},
                            "extra_pairs": {k: sum(len(s.pairs.get(k, [])) for s in S) for k in sorted({k for s in S for k in s.pairs})}}
        return {k: one(getattr(self, k)) for k in ("train", "val", "test")}


def _draw(pool: list[Series], n: int, colorsvg_fraction: float | None, rs: random.Random) -> list[Series]:
    if colorsvg_fraction is None: return pool[:n]
    cs = [s for s in pool if s.dataset == "colorsvg"]; pp = [s for s in pool if s.dataset != "colorsvg"]; nc = round(n * colorsvg_fraction)
    return rs.sample(cs, min(nc, len(cs))) + rs.sample(pp, min(n - nc, len(pp)))


def _base(pool: list[Series], n: int, shares: dict | None) -> list[Series]:
    """First n series of the base pool, or, with base_tag_shares = {tag: {value: share}}, round(share x n) series per value (fixed order)."""
    if not shares: return pool[:n]
    if len(shares) != 1: raise ValueError("data.base_tag_shares: one tag at a time, e.g. {colour: {bw: .3, multi: .7}}")
    (tag, sh), = shares.items(); tot = sum(float(v) for v in sh.values()); out = []
    for v, w in sh.items():
        sub = [s for s in pool if s.tags.get(tag) == v]; m = round(n * float(w) / tot)
        if m > len(sub): print(f"WARNING data.base_tag_shares: {tag}={v} asks {m} series, only {len(sub)} in the base pool", flush=True)
        out += sub[:m]
    return out


VAL_FILE = DATASET_DIR / "val_series.json"   # frozen validation ids (scripts/dataset/3_dataset_mix/freeze_val.py)


def frozen_val(val_per_stratum: dict) -> set | None:
    """Frozen val ids when VAL_FILE exists and was made with the same val_per_stratum; else None (shuffle rule below)."""
    if not VAL_FILE.exists(): return None
    f = json.loads(VAL_FILE.read_text())
    return {p for v in f["pids"].values() for p in v} if f["val_per_stratum"] == dict(val_per_stratum) else None


def make_splits(cfg: DataConfig, seed: int = 0) -> Splits:
    """One fixed shuffle of the train series (Random(0)); per stratum, the first val_per_stratum[k] series are the validation set and the rest,
    in that same order, the train pool of the stratum. Val is therefore the same for every run and disjoint from every train set.
    When VAL_FILE holds frozen ids for the same val_per_stratum, those are the val set instead, so growing the data does not change val."""
    tr, te = load_series(cfg.min_positive_levels, cfg.hard_negatives, cfg.policy_positives, cfg.pair_kinds)
    if cfg.tag_filter:
        keep = lambda s: all(s.tags.get(k) in set(v) for k, v in cfg.tag_filter.items())
        tr, te = [s for s in tr if keep(s)], [s for s in te if keep(s)]
    random.Random(0).shuffle(tr)
    bad = set(cfg.val_per_stratum) - set(STRATA) | (set(cfg.extra or {}) - set(STRATA) - {"policy_pair"})
    if bad: raise ValueError(f"unknown strata {sorted(bad)}, known {list(STRATA)}")
    if cfg.extra and "policy_pair" in cfg.extra: raise ValueError("data.extra: policy_pair is the base (use data.base_fraction)")
    by = {k: [s for s in tr if stratum(s) == k] for k in STRATA}
    frozen = frozen_val(cfg.val_per_stratum)
    if frozen is not None:   # val ids frozen on disk: unchanged when new series are added to the pool
        va = [s for k in STRATA for s in by[k] if s.pid in frozen]; pool = {k: [s for s in by[k] if s.pid not in frozen] for k in STRATA}
    else:
        va = [s for k in STRATA for s in by[k][:int(cfg.val_per_stratum.get(k, 0))]]
        pool = {k: by[k][int(cfg.val_per_stratum.get(k, 0)):] for k in STRATA}
    rs = random.Random(seed + 7)
    if cfg.extra is None:   # legacy: natural pool, n_train series, ColorSVG share
        rest = [s for s in tr if s.pid not in {v.pid for v in va}]; n = cfg.n_train or len(rest)
        out = _draw(rest, n, cfg.colorsvg_fraction, rs)
    else:
        nb = round(len(pool["policy_pair"]) * cfg.base_fraction); out = _base(pool["policy_pair"], nb, cfg.base_tag_shares)
        for k, share in cfg.extra.items():
            m = round(nb * float(share))
            if m > len(pool[k]): print(f"WARNING data.extra: {k} asks {m} series ({share:g} x base {nb}), only {len(pool[k])} available", flush=True)
            out = out + pool[k][:m]
    rs.shuffle(out)
    if cfg.n_test: te = te[:cfg.n_test]
    return Splits(out, va, te)


class LevelSampler:
    """Drops non-finished images of a training series at random, by kind (data.keep_*). At least two images remain."""

    def __init__(self, cfg: DataConfig, rng: random.Random):
        self.rng = rng
        self.q = {-5: cfg.keep_hard_negative, -4: cfg.keep_wrong_subject, -3: cfg.keep_wrong_subject, -2: cfg.keep_noise, -1: cfg.keep_noise, 0: cfg.keep_primitive}
        self.q_part = cfg.keep_part
        self.active = any(v < 1 for v in list(self.q.values()) + [self.q_part])

    def __call__(self, s: Series) -> Series:
        if not self.active: return s
        n = len(s.levels); keep = [i for i, l in enumerate(s.levels) if i == n - 1 or self.rng.random() < self.q.get(l, self.q_part)]
        if len(keep) < 2: keep = sorted(set(keep) | {0})
        return s.subset(keep)
