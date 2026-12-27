"""hard_edit: the smallest edit of the natural SVG that the 27B no longer accepts.

1. The natural SVG must be readable for the 27B (P >= natural_min); otherwise "worse than the natural" means nothing.
2. For each operator (scramble, jitter, stretch, drop, cut, polygonize) a ladder of increasing strengths is applied with the SVG editor
   (svg_drawer.generative_svg.rl.svg_harness, <path>-only SVGs). Bisection on the ladder finds the weakest strength the 27B rejects (P < reject):
   that edit is the hard negative ("inferior but not too simple").
3. The strongest strength still accepted (P >= accept) is kept in meta as `accepted_edit`: a visibly edited but readable drawing, so edit
   artifacts alone cannot predict the label.
Pair: positive = natural render, negative = weakest rejected edit. One pair per operator that breaks the drawing, at most `max_pairs`.
Cost: 1 + ~3 calls per operator tried (bisection over 6 strengths), capped by `max_calls`.
"""
from __future__ import annotations

from .base import stable_seed, GenContext, Pair, PairGenerator, Skip

LADDERS = {   # operator -> increasing strengths (params of Doc.apply)
    "scramble": [{"rot": 5, "move": .01}, {"rot": 10, "move": .02}, {"rot": 20, "move": .04}, {"rot": 30, "move": .07}, {"rot": 45, "move": .1}, {"rot": 70, "move": .15}],
    "jitter": [{"amp": .004}, {"amp": .008}, {"amp": .015}, {"amp": .025}, {"amp": .04}, {"amp": .07}],
    "stretch": [{"sx": 1.1, "sy": .9}, {"sx": 1.2, "sy": .83}, {"sx": 1.35, "sy": .74}, {"sx": 1.5, "sy": .66}, {"sx": 1.8, "sy": .55}, {"sx": 2.2, "sy": .45}],
    "drop": [{"frac": .1}, {"frac": .2}, {"frac": .3}, {"frac": .45}, {"frac": .6}, {"frac": .8}],
    "cut": [{"prob": .05}, {"prob": .1}, {"prob": .2}, {"prob": .3}, {"prob": .45}, {"prob": .65}],
    "polygonize": [{"prob": .2}, {"prob": .4}, {"prob": .6}, {"prob": .8}, {"prob": 1.}],
}


class HardEdit(PairGenerator):
    name = "hard_edit"; needs_labeler = True

    def __init__(self, operators=("scramble", "jitter", "drop", "stretch", "cut", "polygonize"), natural_min: float = .5, accept: float = .5,
                 reject: float = .2, max_pairs: int = 2, max_calls: int = 14, seed: int = 0):
        super().__init__(operators=list(operators), natural_min=natural_min, accept=accept, reject=reject, max_pairs=max_pairs, max_calls=max_calls, seed=seed)

    def _edit(self, doc, op, p, seed):
        if op == "drop":   # remove a random share of the elements (at least one, never all)
            import random
            n = len(doc.elems); k = min(n - 1, max(1, round(p["frac"] * n)))
            if k < 1: return None
            ids = random.Random(seed).sample(range(n), k); return doc.apply("drop", ids, {}, seed)
        return doc.apply(op, [], p, seed)

    def generate(self, sample, ctx: GenContext):
        from svg_drawer.generative_svg.rl.svg_harness import Doc, diagnostics
        P = self.params
        try: doc = Doc.parse(sample.svg); assert doc.elems
        except Exception: return Skip("not editable (non-path SVG)")
        nat = ctx.natural_png(sample)
        if nat is None: return Skip("render failed")
        nat_path, nat_png = nat; calls = 0
        p_nat = ctx.label(nat_png, sample); calls += 1
        if p_nat is None: return Skip("labeler failed")
        if p_nat < P["natural_min"]: return Skip("natural not readable", {"p_natural": round(p_nat, 4)})
        ops = list(P["operators"]); rng = __import__("random").Random(f"{P['seed']}:{sample.id}"); rng.shuffle(ops)
        if len(doc.elems) < 2: ops = [o for o in ops if o not in ("drop", "scramble")]
        pairs = []; tried = {}
        for op in ops:
            if len(pairs) >= P["max_pairs"] or calls + 2 > P["max_calls"]: break
            ladder = LADDERS[op]; cache = {}

            def score(i):
                nonlocal calls
                if i in cache: return cache[i]
                d = self._edit(doc, op, ladder[i], seed=stable_seed(sample.id, op, i))
                png = d.render(1000) if d is not None else None
                if not png: cache[i] = (None, None, None); return cache[i]
                pr = ctx.label(png, sample); calls += 1; cache[i] = (pr, png, d); return cache[i]

            top, _, _ = score(len(ladder) - 1)
            if top is None or top >= P["reject"]: tried[op] = "does not break"; continue
            lo, hi = -1, len(ladder) - 1          # lo: accepted or natural, hi: rejected
            while hi - lo > 1 and calls < P["max_calls"]:
                mid = (lo + hi) // 2; pm, _, _ = score(mid)
                if pm is not None and pm < P["reject"]: hi = mid
                else: lo = mid
            ph, png_h, d_h = score(hi)
            meta = {"operator": op, "strength": ladder[hi], "strength_index": hi, "p_natural": round(p_nat, 4), "p_negative": round(ph, 4),
                    "change": diagnostics(doc, d_h, 256), "ladder_scores": {i: (round(v[0], 4) if v[0] is not None else None) for i, v in sorted(cache.items())}}
            if lo >= 0 and cache[lo][0] is not None and cache[lo][0] >= P["accept"]:
                meta["accepted_edit"] = {"path": ctx.save(f"{sample.id}_{op}_acc", cache[lo][1]), "strength": ladder[lo], "p": round(cache[lo][0], 4)}
            pairs.append(Pair(self.name, sample.id, sample.split, nat_path, ctx.save(f"{sample.id}_{op}_rej", png_h), meta)); tried[op] = "pair"
        if not pairs: return Skip("no operator breaks it within budget", {"p_natural": round(p_nat, 4), "tried": tried, "calls": calls})
        for p in pairs: p.meta["calls"] = calls
        return pairs
