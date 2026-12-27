"""Evaluate judges on the loop metrics (M1 description AUC, M2 null ladder, M3 agreement with the 27B on policy drawings).

Inference only (0.8B, no 27B). Test = the 78 held-out paper ladders; policy drawings = the gate (coarse_v1, generation 0, p27 already stored).
    PYTHONPATH=src .venv/bin/python scripts/judge/eval_loop_metrics.py --judge untrained=- --judge v4=data/ruler/pairjudge/listwise_v4/adapter
    -> data/judge_loop/initial/<name>.json (+ per-image scores) and summary.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402
from svg_drawer.dataset.mix.series import load_series  # noqa: E402
from svg_drawer.judge.experiment.gate import load_gate  # noqa: E402
from svg_drawer.judge.experiment.model import Judge, ModelConfig  # noqa: E402
from svg_drawer.judge.loop_metrics import m1_description_auc, m2_null_ladder, m3_all, other_descriptions  # noqa: E402

OUT = ROOT / "data/judge_loop/initial"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--judge", action="append", required=True, help="name=adapter_path ('-' = untrained)")
    ap.add_argument("--k-other", type=int, default=3); ap.add_argument("--out", default=str(OUT)); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    _, test = load_series(min_positive=3, with_hard_negatives=False, with_policy_positives=False)
    gate = [g for h in ("select", "report") for g in load_gate()[h]]
    others = other_descriptions([s.rubric for s in test], a.k_other)
    print(f"test ladders {len(test)}, gate drawings {len(gate)}", flush=True)
    summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
    for spec in a.judge:
        name, path = spec.split("=", 1); t0 = time.time()
        J = Judge(ModelConfig(lora_rank=0 if path == "-" else 64, init_adapter=None if path == "-" else str(ROOT / path))); J.model.eval()
        P = lambda img, rub: float(torch.sigmoid(J.z(img, rub)))
        with torch.no_grad():
            ladders = [{lv: P(im, s.rubric) for lv, im in zip(s.levels, s.images) if lv >= 0} for s in test]
            own = [ld[max(ld)] for ld in ladders]
            other = [P(s.images[-1], test[j].rubric) for s, js in zip(test, others) for j in js]
            p08 = [P(g.image, g.rubric) for g in gate]
        r = {"m1_description_auc": m1_description_auc(own, other), **m2_null_ladder(ladders), **m3_all([g.prompt_id for g in gate], p08, [g.p27 for g in gate]),
             "gate_mean_p08": sum(p08) / len(p08), "seconds": round(time.time() - t0)}
        (out / f"{name}.json").write_text(json.dumps({"metrics": r, "ladders": [{"pid": s.pid, "p": {str(k): v for k, v in d.items()}} for s, d in zip(test, ladders)],
                                                      "other": other, "gate": [{"name": g.name, "p27": g.p27, "p08": p} for g, p in zip(gate, p08)]}))
        summary[name] = r; (out / "summary.json").write_text(json.dumps(summary, indent=1))
        print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
        del J; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
