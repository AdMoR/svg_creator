"""Gate numbers for a scored GRPO eval tag (p08 = 0.8B judge, p27 = Qwen3.8-27B): usage: ruler_gate_report.py <tag>"""
import json, sys
from pathlib import Path
import numpy as np
R = [json.loads(l) for l in (Path(__file__).resolve().parents[2] / "data/ruler/rl08/eval" / sys.argv[1] / "rows.jsonl").open()]
V = [r for r in R if r["valid"] and r["p27"] is not None]; a = np.array([r["p08"] for r in V]); b = np.array([r["p27"] for r in V]); by = {}
for r in V: by.setdefault(r["rid"], []).append(r)
L = [v for v in by.values() if len(v) > 1]
print("GATE", sys.argv[1], json.dumps({"drawings": len(V), "p08_above_.8": int((a > .8).sum()), "of_those_p27_below_.1": round(float((b[a > .8] < .1).mean()), 3) if (a > .8).any() else None,
      "p27_pick_by_08": round(float(np.mean([max(v, key=lambda r: r["p08"])["p27"] for v in L])), 3), "p27_random": round(float(np.mean([np.mean([r["p27"] for r in v]) for v in L])), 3),
      "p27_pick_by_27": round(float(np.mean([max(r["p27"] for r in v) for v in L])), 3)}))
