"""Hierarchical rubric scoring.

A rubric is a forest of statements: level 1 = overall organisation of the drawing, level 2 = a specific object,
level 3 = detail/format of that object. Every item except level 1 has a `parent` item id. An item earns credit only
if it passes AND its parent chain is credited, so correct details of a missing object are worth nothing.
"""
from __future__ import annotations

from collections.abc import Sequence


def credited(parents: Sequence[int], passed: Sequence[bool]) -> list[bool]:
    """parents[i] = index of the parent item or -1. Parents must precede children (checked)."""
    out: list[bool] = []
    for i, (p, ok) in enumerate(zip(parents, passed)):
        assert p < i, "parent must precede child"
        out.append(bool(ok) and (p < 0 or out[p]))
    return out


def hier_score(parents: Sequence[int], passed: Sequence[bool], levels: Sequence[int] | None = None) -> tuple[float, dict]:
    c = credited(parents, passed)
    n = len(c)
    info = {"raw": sum(passed) / n if n else 0.0}
    if levels is not None:
        for lv in (1, 2, 3):
            idx = [i for i, l in enumerate(levels) if l == lv]
            info[f"L{lv}"] = sum(c[i] for i in idx) / len(idx) if idx else float("nan")
    return (sum(c) / n if n else 0.0), info


def judge_hier(judge_p_yes, png: bytes, statements: Sequence[str], parents: Sequence[int], tau: float) -> tuple[list[bool], list[float]]:
    """Evaluate level by level, skipping children whose parent already failed (saves judge calls).
    judge_p_yes(pngs, stmts) -> p(yes) list. Returns (passed, p_yes); skipped items get passed=False, p=nan."""
    n = len(statements)
    depth = [0] * n
    for i, p in enumerate(parents):
        depth[i] = 0 if p < 0 else depth[p] + 1
    passed, probs = [False] * n, [float("nan")] * n
    alive = [p < 0 for p in parents]
    for d in range(max(depth) + 1 if n else 0):
        idx = [i for i in range(n) if depth[i] == d and alive[i]]
        if not idx:
            break
        ps = judge_p_yes([png] * len(idx), [statements[i] for i in idx])
        for i, p in zip(idx, ps):
            probs[i] = float(p); passed[i] = p > tau
        for j in range(n):
            if parents[j] in idx and passed[parents[j]]:
                alive[j] = True
    return passed, probs


def hier_score_neg(parents: Sequence[int], passed: Sequence[bool], levels: Sequence[int] | None, neg_hit: Sequence[bool], w_frac: float = 0.33) -> tuple[float, dict]:
    """score = (credited_pos - w * n_neg_hit) / n_pos with w = w_frac * n_pos, i.e. every triggered negative rubric
    subtracts w_frac (default 0.33) from the positive share. Not clipped: use `score_clip` for reporting."""
    s, info = hier_score(parents, passed, levels)
    n_neg = int(sum(bool(x) for x in neg_hit)); raw = s - w_frac * n_neg
    return raw, {**info, "pos_score": s, "n_neg": n_neg, "score_clip": max(0.0, raw)}


NEG_PENALTY = {"unrecognisable": 0.15, "child": 0.30}   # chaos / speckle only count if `unrecognisable` fired; one 0.30 whatever number of children fire


def hier_score_neg2(parents: Sequence[int], passed: Sequence[bool], levels: Sequence[int] | None, unrec: bool, chaos: bool, speckle: bool,
                    p_root: float = 0.15, p_child: float = 0.30) -> tuple[float, dict]:
    """Hierarchical negative rubric: root = 'unrecognisable'; children 'chaos' and 'speckle' are only evaluated/counted when the root fired.
    score = pos_share - p_root*[unrec] - p_child*[unrec and (chaos or speckle)]. Not clipped (`score_clip` is)."""
    s, info = hier_score(parents, passed, levels)
    child = bool(unrec and (chaos or speckle)); pen = p_root * bool(unrec) + p_child * child
    return s - pen, {**info, "pos_score": s, "neg_unrec": bool(unrec), "neg_child": child, "neg_penalty": pen, "score_clip": max(0.0, s - pen)}
