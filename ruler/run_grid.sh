#!/usr/bin/env bash
# judge grid search + 10 greedy follow-up experiments (MLflow experiment svg_drawer/judge_grid_v5); resumable (finished runs are skipped).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source .venv/bin/activate; export PYTHONPATH=src MLFLOW_DISABLE_AGENT_HINT=1 MLFLOW_TRACKING_URI=http://127.0.0.1:5000
python scripts/judge/ruler_grid.py
echo "$(date '+%F %T') ALL_DONE"
