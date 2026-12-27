"""Metrics of the judge <-> policy loop (plan: ruler/JUDGE_LOOP_PLAN.md).

M1  description AUC   natural drawing under its own description vs under other samples' descriptions; AUC of P(yes). Hard requirement.
M2  null ladder       the "positive edited to null" ladder (level 0 = primitive form ... +P = finished natural drawing):
                        order  = share of level pairs (i < j) with P(i) < P(j)                      hard requirement (pairwise constraints)
                        ends   = P(null) and P(positive); preferred 0 / 1, but 0.4 / 0.6 is acceptable  loose, reported
M3a within-prompt    among pairs of drawings of the same prompt that the 27B clearly separates (|p27 a - p27 b| >= MIN_GAP), the share the judge
    agreement         orders the same way. The loop objective: GRPO normalises rewards within a prompt's group, so only this ranking matters.
M3b best-of-n gain    27B score of the judge's pick in each prompt's group, scaled so a random pick = 0 and the 27B's own pick = 1. Reported.
M3  global agreement  Spearman / Pearson of p08 vs p27 over all drawings: diagnostic only (dominated by the many drawings with p27 ~ 0).
p27 is only used for these metrics and for thresholded pair labels (accepted / rejected), never as a regression target.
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


MIN_GAP = .1


def _groups(prompt_ids, p08, p27):
    from collections import defaultdict
    g = defaultdict(list)
    for k, a, b in zip(prompt_ids, p08, p27): g[k].append((float(a), float(b)))
    return list(g.values())


def m3a_within_prompt(groups: list[list[tuple]], min_gap: float = MIN_GAP) -> dict:
    """groups: per prompt, [(p08, p27), ...]."""
    ok = [(x1 - x2) * (y1 - y2) > 0 for g in groups for i, (x1, y1) in enumerate(g) for (x2, y2) in g[i + 1:] if abs(y1 - y2) >= min_gap]
    return {"m3a_within_prompt": float(np.mean(ok)) if ok else float("nan"), "m3a_pairs": len(ok)}


def m3b_best_of_n(groups: list[list[tuple]]) -> dict:
    G = [g for g in groups if len(g) >= 2]
    pick = np.mean([max(g)[1] for g in G]); rnd = np.mean([np.mean([y for _, y in g]) for g in G]); orc = np.mean([max(y for _, y in g) for g in G])
    return {"m3b_best_of_n_gain": float((pick - rnd) / (orc - rnd)) if orc > rnd else float("nan"), "m3b_p27_judge_pick": float(pick),
            "m3b_p27_random": float(rnd), "m3b_p27_oracle": float(orc)}


def m3_all(prompt_ids, p08, p27, min_gap: float = MIN_GAP, n_boot: int = 1000, seed: int = 0) -> dict:
    """M3a, M3b, global M3, with 95% bootstrap intervals over prompts for M3a / M3b."""
    G = _groups(prompt_ids, p08, p27); rng = np.random.default_rng(seed)
    r = {**m3a_within_prompt(G, min_gap), **m3b_best_of_n(G), **m3_policy_agreement(p08, p27)}
    A, B = [], []
    for _ in range(n_boot):
        S = [G[i] for i in rng.integers(0, len(G), len(G))]; A.append(m3a_within_prompt(S, min_gap)["m3a_within_prompt"]); B.append(m3b_best_of_n(S)["m3b_best_of_n_gain"])
    ci = lambda x: [round(float(np.nanpercentile(x, 2.5)), 3), round(float(np.nanpercentile(x, 97.5)), 3)]
    return {**r, "m3a_ci": ci(A), "m3b_ci": ci(B), "m3_prompts": len(G)}
