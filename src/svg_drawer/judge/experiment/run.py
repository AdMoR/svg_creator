"""Run one judge experiment from a config file.

    python -m svg_drawer.judge.experiment.run configs/judge/reference.yaml [key=value ...] [--smoke] [--no-tracking] [--print-config]

Overrides use dotted keys: optim.lr=1e-5  losses.calibration.weight=0.5  data.keep_noise=0.5  name=my_run
--smoke: 8 train series (legacy) or ~10 (base mode) / 4 val / 4 test series, 10 gate drawings per half, 1 epoch, MLflow experiment svg_drawer/judge_smoke.
"""
from __future__ import annotations

import argparse

from .config import load_config


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("overrides", nargs="*")
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--no-tracking", action="store_true"); ap.add_argument("--print-config", action="store_true")
    a = ap.parse_args(argv)
    ov = list(a.overrides)
    if a.smoke:
        ov = ["data.n_train=8", "data.base_fraction=0.0015", "data.val_per_stratum={policy_pair: 2, hard_negative: 1, ladder_only: 1}", "data.n_test=4", "data.gate_limit=10", "optim.max_epochs=1", "optim.grad_accum=2", "eval.every_epochs=0.5", "eval.log_every_steps=1",
              "eval.n_example_sheets=1", "experiment=svg_drawer/judge_smoke", "output_root=data/judge_runs/smoke"] + ov
    cfg = load_config(a.config, ov)
    if a.print_config:
        import yaml; print(yaml.safe_dump(cfg.to_dict(), sort_keys=False)); return
    from .trainer import Experiment
    Experiment(cfg, tracking=not a.no_tracking).run()


if __name__ == "__main__":
    main()
