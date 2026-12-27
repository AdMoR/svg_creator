"""Policy-drawing gate of the judge experiments: 480 drawings of the coarse_v1 policy (120 held-out prompts x 4) scored by Qwen 27B
(data/ruler/rl08/eval/before). Half "select" (even prompt index) is used for model selection, half "report" only at the end.
The training data (series, strata, mix) lives in svg_drawer.dataset.mix.series.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass

from svg_drawer.common.config import ROOT

GATE_DIR = ROOT / "data/ruler/rl08/eval/before"


@dataclass
class GateDrawing:
    name: str
    prompt_id: str
    group: str
    half: str           # "select" / "report"
    rubric: dict
    png: bytes
    p27: float

    @property
    def image(self): return io.BytesIO(self.png)


def load_gate(limit: int = 0) -> dict[str, list[GateDrawing]]:
    rows = [json.loads(l) for l in (GATE_DIR / "rows.jsonl").open()]
    rids = sorted({r["rid"] for r in rows}); half = {rid: ("select" if i % 2 == 0 else "report") for i, rid in enumerate(rids)}
    out = {"select": [], "report": []}
    for r in rows:
        if r["p27"] is None or not r["valid"]: continue
        out[half[r["rid"]]].append(GateDrawing(r["name"], r["rid"], r.get("group", ""), half[r["rid"]], {"instruction": r["instruction"], "items": r["items"]}, (GATE_DIR / f"{r['name']}.png").read_bytes(), r["p27"]))
    if limit: out = {k: v[:limit] for k, v in out.items()}
    return out
