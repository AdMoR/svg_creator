#!/usr/bin/env bash
# Ordered-series dataset (27B assigns stages, then grades), then list-wise training of the 0.8B judge. Build and grade are resumable.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source .venv/bin/activate; export PYTHONPATH=src
log(){ echo "$(date '+%F %T') $*"; }
judge_down(){ [ -f data/ruler/judge.pid ] && kill "$(cat data/ruler/judge.pid)" 2>/dev/null; rm -f data/ruler/judge.pid; sleep 10; }
PAR=2 SLOT_CTX=8192 bash ruler/judge_server.sh || exit 1
log "build"; python scripts/dataset/2_pair_generation/ladder/ruler_series.py build || { judge_down; exit 1; }
python scripts/dataset/2_pair_generation/ladder/ruler_series.py build   # second pass retries failed calls
log "grade"; python scripts/dataset/2_pair_generation/ladder/ruler_series.py grade || { judge_down; exit 1; }
judge_down
log "train"; python scripts/judge/archive/ruler_train_listwise.py 2>&1 | grep --line-buffered -E '^(series|TEST|VAL|epoch|early|saved)|Error|error'
log "ALL_DONE"
