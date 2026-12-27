"""GRPO reward: (R0 + sum w_i judge(Ri) [+ sum not judge(control)]) / (1 + sum w_i + n_controls); R0 fail -> 0.

Item weights (grouping "A"): identity 3, structure 2, appearance 1, background 0.5; R0 and controls weigh 1.
Without weights every item counts 1 (the original share-of-items-passed reward)."""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from svg_drawer.common.seeds.render import Renderer

_FENCE = re.compile(r"```(?:svg|xml)?\s*(.*?)```", re.S)
_SVG = re.compile(r"<svg\b[^>]*/>|<svg\b.*?</svg\s*>", re.S | re.I)  # self-closing <svg/> is valid too


def extract_svg(completion: str) -> str | None:
    """First <svg ...>...</svg>; tolerates ``` fences and a leading <think> block. None if absent."""
    text = re.sub(r"<think>.*?</think>", "", completion, flags=re.S)
    m = _FENCE.search(text)
    if m:
        text = m.group(1)
    m = _SVG.search(text)
    return m.group(0) if m else None


_TEXT = re.compile(r"<text\b", re.I)


GROUP_WEIGHT = {"identity": 3.0, "structure": 2.0, "appearance": 1.0, "background": 0.5}
CATEGORY_GROUP = {
    "object": "identity", "shape": "identity",
    "count": "structure", "relation": "structure", "position": "structure", "layout": "structure",
    "direction": "structure", "size": "structure", "orientation": "structure",
    "color": "appearance", "style": "appearance", "pattern": "appearance", "detail": "appearance",
    "background": "background",
}


def item_weight(category: str | None) -> float:
    return GROUP_WEIGHT[CATEGORY_GROUP.get(category or "", "appearance")]


# Judge interface: given one render and a list of statements, return p(yes) per statement.
JudgeFn = Callable[[bytes, Sequence[str]], Sequence[float]]


def reward(png: bytes | None, rubric: Sequence[str], judge: JudgeFn, tau: float, controls: Sequence[str] = (),
           weights: Sequence[float] | None = None) -> tuple[float, dict]:
    """Score one already-rendered completion. png None means R0 failed."""
    if png is None:
        return 0.0, {"r0": False}
    stmts = list(rubric) + list(controls)
    probs = list(judge(png, stmts)) if stmts else []
    yes = [p > tau for p in probs]
    w = list(weights) if weights is not None else [1.0] * len(rubric)
    passed = 1 + sum(wi for wi, y in zip(w, yes[: len(rubric)]) if y) + sum(not y for y in yes[len(rubric):])
    return passed / (1 + sum(w) + len(controls)), {"r0": True, "p_yes": probs, "items": yes[: len(rubric)]}


def reward_batch(completions: Sequence[str], rubrics: Sequence[Sequence[str]], judge: JudgeFn, tau: float,
                 renderer: Renderer, controls: Sequence[Sequence[str]] | None = None, text_penalty: float = 0.0,
                 weights: Sequence[Sequence[float]] | None = None) -> list[tuple[float, dict]]:
    svgs = [extract_svg(c) for c in completions]
    idx = [i for i, s in enumerate(svgs) if s]
    pngs = dict(zip(idx, renderer.render_many([svgs[i] for i in idx]))) if idx else {}
    out = [reward(pngs.get(i), rubrics[i], judge, tau, (controls or [()] * len(svgs))[i],
                    weights[i] if weights else None) for i in range(len(svgs))]
    if text_penalty:  # typed glyphs instead of drawn shapes (review of run 2 found <text> 11% -> 33%)
        out = [(max(0.0, r - text_penalty), {**info, "text_penalty": True}) if svgs[i] and _TEXT.search(svgs[i]) and info.get("r0") else (r, info)
               for i, (r, info) in enumerate(out)]
    return out
