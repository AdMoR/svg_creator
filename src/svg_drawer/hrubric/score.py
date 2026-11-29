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
