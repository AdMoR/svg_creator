"""Stage-1 (coarse) GRPO reward: free-text judge statements only, no annotated rubrics.

valid SVG:  r = pos - neg,  pos in [0,1], neg in [0,0.45]  ->  r in [-0.45, 1]
  pos = 0.5 * (0.3*c1 + 0.5*c2 + 0.2*c3)  +  0.5 * p_caption       (c_k = cumulative-min of tier probabilities p1..pk)
  neg = 0.15*[unrecognisable] + 0.30*[unrecognisable and (chaos or speckle)]     (thresholds tau_neg.json)
invalid / unrenderable / truncated SVG: INVALID = -0.5 (below any valid score); incomplete (no closing </svg>: loop-killed or still unfinished at the cap) = INCOMPLETE = -0.6, worse than a noise image (-0.45)."""
from __future__ import annotations

import json
from pathlib import Path

from svg_drawer.judge.noise import NEG_STATEMENTS

INVALID = -0.5          # closed SVG that does not render
INCOMPLETE = -0.6       # never closed: loop-killed in round 1 or clipped at the cap; worse than a pure-noise image
TIERS = ["This resembles {x}.", "This looks precisely like how {x} would typically be depicted.", "This looks like {x} with many fine details."]
art = lambda s: ("an " if s[0].lower() in "aeiou" else "a ") + s


def statements(subject: str, caption: str) -> list[str]:
    x = art(subject)
    return [t.format(x=x) for t in TIERS] + [f"The image shows: {caption}", NEG_STATEMENTS["unrecognisable"], NEG_STATEMENTS["chaos"], NEG_STATEMENTS["speckle"]]


def combine(p: list[float], tau_neg: dict) -> tuple[float, dict]:
    c1 = p[0]; c2 = min(c1, p[1]); c3 = min(c2, p[2])
    pos = 0.5 * (0.3 * c1 + 0.5 * c2 + 0.2 * c3) + 0.5 * p[3]
    unrec, chaos, speck = p[4] > tau_neg["unrecognisable"], p[5] > tau_neg["chaos"], p[6] > tau_neg["speckle"]
    neg = 0.15 * unrec + 0.30 * (unrec and (chaos or speck))
    return pos - neg, {"pos": pos, "neg": neg, "c": [c1, c2, c3], "cap": p[3], "unrec": unrec, "chaos": chaos, "speckle": speck}


def load_tau_neg(judge_dir: str) -> dict:
    return json.loads((Path(judge_dir) / "tau_neg.json").read_text())
