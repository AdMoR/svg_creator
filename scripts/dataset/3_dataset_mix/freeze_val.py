"""Freeze the validation series ids to data/dataset/val_series.json, so the val set stays the same when the data grows (new ladders, new
policy pairs). make_splits() uses the file whenever the config's val_per_stratum matches the one frozen here.

Run once, before adding data; the default reproduces the val set of every run so far (ladders with >= 3 build-up steps, default
val_per_stratum). Refuses to overwrite an existing file unless --force.

    PYTHONPATH=src .venv/bin/python scripts/dataset/3_dataset_mix/freeze_val.py [--min-positive 3] [--force]
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "src"))
from svg_drawer.dataset.mix import series as D  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--min-positive", type=int, default=3); ap.add_argument("--force", action="store_true"); a = ap.parse_args()
if D.VAL_FILE.exists() and not a.force: sys.exit(f"{D.VAL_FILE} exists (use --force to overwrite)")
D.VAL_FILE.unlink(missing_ok=True)
cfg = D.DataConfig(min_positive_levels=a.min_positive); va = D.make_splits(cfg).val
pids = {k: [s.pid for s in va if D.stratum(s) == k] for k in D.STRATA}
D.VAL_FILE.write_text(json.dumps({"created": str(date.today()), "min_positive_levels": a.min_positive, "val_per_stratum": cfg.val_per_stratum, "pids": pids}, indent=1))
print(D.VAL_FILE, {k: len(v) for k, v in pids.items()})
