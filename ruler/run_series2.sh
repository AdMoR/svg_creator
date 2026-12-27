#!/usr/bin/env bash
# v2 series (primitive level 0, +1..+8 parts, -1..-2 noise; no grading), then list-wise training with calibration, 3 epochs, MLflow on :5000.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source .venv/bin/activate; export PYTHONPATH=src MLFLOW_DISABLE_AGENT_HINT=1
log(){ echo "$(date '+%F %T') $*"; }
judge_down(){ [ -f data/ruler/judge.pid ] && kill "$(cat data/ruler/judge.pid)" 2>/dev/null; rm -f data/ruler/judge.pid; sleep 10; }
PAR=2 SLOT_CTX=8192 bash ruler/judge_server.sh || exit 1
log "build"; python scripts/dataset/2_pair_generation/ladder/ruler_series2.py || { judge_down; exit 1; }
python scripts/dataset/2_pair_generation/ladder/ruler_series2.py   # second pass retries failed calls
judge_down
log "train"; MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python scripts/judge/archive/ruler_train_listwise2.py 2>&1 | grep --line-buffered -E '^(series|TEST|VAL|epoch|CKPT|saved)|Error|error|Traceback'
log "ALL_DONE"
