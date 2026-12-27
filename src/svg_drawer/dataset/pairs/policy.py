"""policy: a coarse_v1 drawing the 27B accepted vs one it rejected, same prompt (same policy, same style).

The drawings and their labels come from the hard-negative mining and its extension (scripts/dataset/2_pair_generation/build_policy_pairs.py:
recover / score / build -> data/ruler/hardneg/policy_accepted.jsonl). This generator only turns that file into pairs (one per accepted drawing);
labelling more candidates is done by build_policy_pairs.py score.
"""
from __future__ import annotations

import json

from svg_drawer.common.config import ROOT

from .base import GenContext, Pair, PairGenerator, Skip

POLICY_FILE = ROOT / "data/ruler/hardneg/policy_accepted.jsonl"
HARDNEG_DIR = ROOT / "data/ruler/hardneg"


class PolicyPairs(PairGenerator):
    name = "policy"

    def __init__(self): super().__init__(); self._rows = None

    def generate(self, sample, ctx: GenContext):
        if self._rows is None: self._rows = {r["pid"]: r for r in map(json.loads, POLICY_FILE.open())} if POLICY_FILE.exists() else {}
        r = self._rows.get(sample.id)
        if not r or not r.get("accepted"): return Skip("no accepted policy drawing")
        if not r.get("hard_negative"): return Skip("no rejected policy drawing")
        neg = str((HARDNEG_DIR / r["hard_negative"]).relative_to(ROOT))
        return [Pair(self.name, sample.id, sample.split, str((HARDNEG_DIR / a).relative_to(ROOT)), neg,
                     {"accepted_rule": "27B P >= .2 (recovered, unscored)", "rejected_source": r.get("hard_negative_source", "mining")}) for a in r["accepted"]]
