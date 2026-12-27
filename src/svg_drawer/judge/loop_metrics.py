"""Metrics of the judge <-> policy loop (plan: ruler/JUDGE_LOOP_PLAN.md).

M1  description AUC   natural drawing under its own description vs under other samples' descriptions; AUC of P(yes). Hard requirement.
M2  null ladder       the "positive edited to null" ladder (level 0 = primitive form ... +P = finished natural drawing):
                        order  = share of level pairs (i < j) with P(i) < P(j)                      hard requirement (pairwise constraints)
                        ends   = P(null) and P(positive); preferred 0 / 1, but 0.4 / 0.6 is acceptable  loose, reported
M3  policy agreement  Spearman (and Pearson) of the judge P(yes) (p08) vs the 27B P(yes) (p27) on drawings of the current policy generation.
                      The loop objective; p27 is only ever used here and for thresholded pair labels, never as a regression target.
"""
from __future__ import annotations

import random

import numpy as np


def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg): return float("nan")
    d = pos[:, None] - neg[None, :]
    return float((d > 0).mean() + .5 * (d == 0).mean())


def m1_description_auc(own: list[float], other: list[float]) -> float:
    return auc(own, other)


def m2_null_ladder(p_by_level: list[dict]) -> dict:
    """p_by_level: one dict per ladder {level: P(yes)} with levels 0..+P (negative levels ignored)."""
    order, lo, hi = [], [], []
    for d in p_by_level:
        L = sorted(k for k in d if k >= 0)
        if len(L) < 2: continue
        ok = [d[a] < d[b] for i, a in enumerate(L) for b in L[i + 1:]]
        order.append(np.mean(ok)); lo.append(d[L[0]]); hi.append(d[L[-1]])
    lo, hi = np.array(lo), np.array(hi)
    return {"m2_order": float(np.mean(order)), "m2_fully_ordered": float(np.mean([o == 1 for o in order])), "m2_p_null": float(lo.mean()),
            "m2_p_positive": float(hi.mean()), "m2_span": float((hi - lo).mean()), "m2_ends_ok": float(np.mean((lo <= .4) & (hi >= .6))), "m2_n": len(order)}


def m3_policy_agreement(p08: list[float], p27: list[float]) -> dict:
    from scipy.stats import pearsonr, spearmanr
    a, b = np.asarray(p08, float), np.asarray(p27, float)
    return {"m3_spearman": float(spearmanr(a, b).statistic), "m3_pearson": float(pearsonr(a, b).statistic), "m3_n": len(a)}


def other_descriptions(rubrics: list[dict], k: int, seed: int = 0) -> list[list[int]]:
    """For each rubric, k indices of other rubrics (fixed seed) whose description is used as the mismatched one."""
    rng = random.Random(seed); n = len(rubrics)
    return [rng.sample([j for j in range(n) if j != i], min(k, n - 1)) for i in range(n)]
