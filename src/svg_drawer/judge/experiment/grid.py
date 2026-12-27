"""Run a list of experiments that differ from one base config by a few overrides; finished runs (result.json present) are skipped, so it resumes.

    python -m svg_drawer.judge.experiment.grid configs/judge/grids/loss_balance.yaml [--dry]

Grid file:
    base: ../reference.yaml          # relative to the grid file
    prefix: lb_                      # run name = prefix + key
    overrides: [experiment=svg_drawer/judge_loss_balance]   # applied to every run
    runs:
      control: []
      rank_x2: [losses.listwise_rank.weight=4]
Prints a table of selection/score and key metrics at the end and writes <output_root>/<prefix>summary.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from svg_drawer.common.config import ROOT

from .config import load_config

SHOW = ["final/selection/score", "final/val/pair_accuracy", "final/val/hard_negative_accuracy", "final/test/pair_accuracy", "final/val/policy_pair_accuracy", "final/val_policy_pair/pair_accuracy", "final/gate_select/spearman_vs_27b", "final/gate_report/spearman_vs_27b"]


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("grid"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--only", nargs="*"); a = ap.parse_args(argv)
    g = yaml.safe_load(Path(a.grid).read_text()); base = Path(a.grid).parent / g["base"]; rows = {}
    for key, ov in g["runs"].items():
        if a.only and key not in a.only: continue
        cfg = load_config(base, list(g.get("overrides", [])) + list(ov or []) + [f"name={g.get('prefix', '')}{key}"])
        out = ROOT / cfg.output_root / cfg.name; res = out / "result.json"
        print(f"== {cfg.name}: {ov}", flush=True)
        if a.dry: continue
        if not res.exists():
            from .trainer import Experiment
            Experiment(cfg).run()
        rows[cfg.name] = {k: json.loads(res.read_text())["final"].get(k.removeprefix("final/")) for k in SHOW}
    if rows:
        print("run".ljust(28) + " ".join(k.split("/", 1)[1][-22:].rjust(23) for k in SHOW))
        for n, r in rows.items(): print(n.ljust(28) + " ".join(f"{r[k]:23.4f}" if r[k] is not None else " " * 23 for k in SHOW))
        (ROOT / cfg.output_root / f"{g.get('prefix', '')}summary.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
