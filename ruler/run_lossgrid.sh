#!/usr/bin/env bash
# Loss-balance grid (scripts/judge/ruler_grid7.py): 10 grid runs + 10 greedy follow-ups, ~45 min each on the 500-series proxy. Resumable (finished runs are skipped). Log: data/ruler/lossgrid/run_lossgrid.log
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source .venv/bin/activate; export PYTHONPATH=src MLFLOW_DISABLE_AGENT_HINT=1 MLFLOW_TRACKING_URI=http://127.0.0.1:5000
python scripts/judge/ruler_grid7.py 2>&1 | grep --line-buffered -E "^(RESULT|MAIN|GRID|EXTRA|SUMMARY|FAILED)|Error|Traceback"
echo "$(date '+%F %T') ALL_DONE"
