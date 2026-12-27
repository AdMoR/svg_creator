"""Pair generators that need no labeler.

noise                   natural vs a heavily corrupted copy (strong scramble + jitter + stray fragments): an easy negative, same colours.
wrong_subject_matched   natural vs the natural SVG of another prompt with the same visual tags (colour class, shape bin) but a different confident
                        semantic category: same style, different subject, so only the subject separates them. Needs the tags (1_sample_tagging).
wrong_subject_single    for the single-shape samples that get no ladder: natural vs another single-shape natural SVG, same colour class, whose
                        concept is clearly different (different confident category, and concept embeddings far apart). Needs the tags.
"""
from __future__ import annotations

from collections import defaultdict

from .base import stable_seed, GenContext, Pair, PairGenerator, Skip


class Noise(PairGenerator):
    """noise: natural SVG vs a heavily corrupted copy (strong scramble + jitter + stray fragments), an easy negative with the same colours."""
    name = "noise"

    def __init__(self, rot: float = 90, move: float = .2, amp: float = .05, fragments: int = 15, seed: int = 0):
        super().__init__(rot=rot, move=move, amp=amp, fragments=fragments, seed=seed)

    def generate(self, sample, ctx: GenContext):
        from svg_drawer.generative_svg.rl.svg_harness import Doc, diagnostics
        P = self.params
        try: doc = Doc.parse(sample.svg); assert doc.elems
        except Exception: return Skip("not editable (non-path SVG)")
        nat = ctx.natural_png(sample)
        if nat is None: return Skip("render failed")
        seed = stable_seed(P["seed"], sample.id)
        d = doc.apply("scramble", [], {"rot": P["rot"], "move": P["move"]}, seed).apply("jitter", [], {"amp": P["amp"]}, seed + 1)
        if P["fragments"]: d = d.apply("fragments", [], {"n": P["fragments"], "size": .03}, seed + 2)
        png = d.render(1000)
        if not png: return Skip("render failed")
        return [Pair(self.name, sample.id, sample.split, nat[0], ctx.save(f"{sample.id}_noise", png), {"change": diagnostics(doc, d, 256)})]


class WrongSubjectMatched(PairGenerator):
    """wrong_subject_matched: natural SVG vs another prompt's natural SVG with the same colour class / shape bin / dataset, different semantic category."""
    name = "wrong_subject_matched"

    def __init__(self, match=("colour", "shape_bin", "dataset"), confident_only: bool = True, seed: int = 0):
        super().__init__(match=list(match), confident_only=confident_only, seed=seed); self._index = None

    def _key(self, sid, ctx):
        t = ctx.tags.get(sid, {}); s = ctx.samples[sid]
        return tuple(s.dataset if k == "dataset" else s.split if k == "split" else t.get(k) for k in self.params["match"]) + (s.split,)

    def _build(self, ctx):
        idx = defaultdict(list)
        for sid, t in ctx.tags.items():
            if sid in ctx.samples and t.get("parse_ok") and (t.get("semantic_confident") or not self.params["confident_only"]): idx[self._key(sid, ctx)].append(sid)
        self._index = {k: sorted(v) for k, v in idx.items()}

    def generate(self, sample, ctx: GenContext):
        if not ctx.tags: return Skip("no tags (run 1_sample_tagging first)")
        if self._index is None: self._build(ctx)
        t = ctx.tags.get(sample.id, {})
        if self.params["confident_only"] and not t.get("semantic_confident"): return Skip("own semantic category uncertain")
        pool = [o for o in self._index.get(self._key(sample.id, ctx), []) if o != sample.id and ctx.tags[o]["semantic"] != t.get("semantic")]
        if not pool: return Skip("no matching sample of another category")
        import random
        other = ctx.samples[random.Random(f"{self.params['seed']}:{sample.id}").choice(pool)]
        a, b = ctx.natural_png(sample), ctx.natural_png(other)
        if a is None or b is None: return Skip("render failed")
        return [Pair(self.name, sample.id, sample.split, a[0], b[0], {"other": other.id, "other_semantic": ctx.tags[other.id]["semantic"], "semantic": t.get("semantic"),
                                                                  "matched_on": {k: t.get(k) for k in self.params["match"] if k in t}})]


SERIES2 = "data/ruler/series2/series.jsonl"
SINGLE_REASONS = ("single shape", "fewer than two visible steps")


class WrongSubjectSingle(PairGenerator):
    """wrong_subject_single: the single-shape samples have no ladder (nothing to build up); pair each with another single-shape drawing that does
    not match its prompt. Pool = samples the ladder builder skipped as single shape / fewer than two visible steps, plus shape bin "1".
    The other drawing has the same colour class and split, a concept embedding (MiniLM) with cosine < max_cos to this one, and a different
    semantic category when both are confident; up to n_pairs different others per sample."""
    name = "wrong_subject_single"

    def __init__(self, max_cos: float = .3, n_pairs: int = 2, tries: int = 50, seed: int = 0):
        super().__init__(max_cos=max_cos, n_pairs=n_pairs, tries=tries, seed=seed); self._pool = None

    def _build(self, ctx):
        import json
        import numpy as np
        from svg_drawer.common.config import ROOT
        from ..tagging.semantic import MODEL, clean
        skip = {r["pid"] for r in map(json.loads, open(ROOT / SERIES2)) if r.get("skip") in SINGLE_REASONS} if (ROOT / SERIES2).exists() else set()
        ids = sorted(i for i in ctx.samples if i in skip or ctx.tags.get(i, {}).get("shape_bin") == "1")
        from sentence_transformers import SentenceTransformer
        emb = SentenceTransformer(MODEL, device="cpu").encode([clean(ctx.samples[i].concept) or ctx.samples[i].instruction for i in ids], batch_size=512, normalize_embeddings=True)
        self._pool = {"ids": ids, "row": {i: k for k, i in enumerate(ids)}, "emb": np.asarray(emb)}
        by = defaultdict(list)
        for i in ids: by[(ctx.tags.get(i, {}).get("colour"), ctx.samples[i].split)].append(i)
        self._pool["by"] = by

    def generate(self, sample, ctx: GenContext):
        import random
        if not ctx.tags: return Skip("no tags (run 1_sample_tagging first)")
        if self._pool is None: self._build(ctx)
        P, pool = self.params, self._pool
        if sample.id not in pool["row"]: return Skip("has a ladder (not single shape)")
        t = ctx.tags.get(sample.id, {}); e = pool["emb"][pool["row"][sample.id]]
        cands = [o for o in pool["by"][(t.get("colour"), sample.split)] if o != sample.id]
        rng = random.Random(f"{P['seed']}:{sample.id}"); rng.shuffle(cands); picked = []
        for o in cands[:P["tries"]]:
            to = ctx.tags.get(o, {}); cos = float(pool["emb"][pool["row"][o]] @ e)
            if cos >= P["max_cos"]: continue
            if t.get("semantic_confident") and to.get("semantic_confident") and to.get("semantic") == t.get("semantic"): continue
            picked.append((o, cos))
            if len(picked) == P["n_pairs"]: break
        if not picked: return Skip("no clearly different single-shape drawing")
        a = ctx.natural_png(sample)
        if a is None: return Skip("render failed")
        out = []
        for o, cos in picked:
            b = ctx.natural_png(ctx.samples[o])
            if b is not None: out.append(Pair(self.name, sample.id, sample.split, a[0], b[0], {"other": o, "concept": sample.concept, "other_concept": ctx.samples[o].concept,
                                                                                         "concept_cos": round(cos, 3), "colour": t.get("colour")}))
        return out or Skip("render failed")
