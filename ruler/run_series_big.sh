#!/usr/bin/env bash
# After run_series.sh: enlarge the dataset to at least 1000 training series, then retrain with a 100-series validation set (logged to MLflow).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source .venv/bin/activate; export PYTHONPATH=src MLFLOW_DISABLE_AGENT_HINT=1
log(){ echo "$(date '+%F %T') $*"; }
judge_down(){ [ -f data/ruler/judge.pid ] && kill "$(cat data/ruler/judge.pid)" 2>/dev/null; rm -f data/ruler/judge.pid; sleep 10; }
log "waiting for run_series.sh"; while pgrep -f '[r]un_series\.sh' >/dev/null; do sleep 60; done
[ -f data/ruler/series/extra.jsonl ] || python scripts/dataset/2_pair_generation/ladder/ruler_series_extra.py --n 900 || exit 1
PAR=2 SLOT_CTX=8192 bash ruler/judge_server.sh || exit 1
log "build"; python scripts/dataset/2_pair_generation/ladder/ruler_series.py build || { judge_down; exit 1; }
python scripts/dataset/2_pair_generation/ladder/ruler_series.py build
usable=$(python -c "import json;print(sum('levels' in s and s['split']=='train' for s in map(json.loads,open('data/ruler/series/series.jsonl'))))")
log "usable training series: $usable"
log "grade"; python scripts/dataset/2_pair_generation/ladder/ruler_series.py grade || { judge_down; exit 1; }
judge_down
log "train"; python scripts/judge/archive/ruler_train_listwise.py --n-val 100 --out data/ruler/pairjudge/listwise_1k 2>&1 | grep --line-buffered -E '^(series|TEST|VAL|epoch|early|saved)|Error|error'
log "ALL_DONE"
