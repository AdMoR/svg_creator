#!/usr/bin/env bash
# 10k run: 8,100 extra train drawings -> v2 series (27B stages) -> v3 series (27B wrong subjects) -> train 1 epoch with checkpoints (MLflow :5000) -> wrong-description check.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source .venv/bin/activate; export PYTHONPATH=src MLFLOW_DISABLE_AGENT_HINT=1 MLFLOW_TRACKING_URI=http://127.0.0.1:5000
log(){ echo "$(date '+%F %T') $*"; }
judge_down(){ [ -f data/ruler/judge.pid ] && kill "$(cat data/ruler/judge.pid)" 2>/dev/null; rm -f data/ruler/judge.pid; sleep 15; }
[ -f data/ruler/series/extra10k.jsonl ] || python scripts/dataset/2_pair_generation/ladder/ruler_series_extra10k.py --n 8100 || exit 1
PAR=2 SLOT_CTX=8192 bash ruler/judge_server.sh || exit 1
log "v2 build"; python scripts/dataset/2_pair_generation/ladder/ruler_series2.py || { judge_down; exit 1; }
python scripts/dataset/2_pair_generation/ladder/ruler_series2.py
log "v3 build"; python scripts/dataset/2_pair_generation/ladder/ruler_series3.py || { judge_down; exit 1; }
python scripts/dataset/2_pair_generation/ladder/ruler_series3.py
judge_down
log "train"; python scripts/judge/ruler_train_listwise3.py --epochs 1 --ckpt-every 400 --name v3_10k --out data/ruler/pairjudge/listwise_v3_10k 2>&1 | grep --line-buffered -E '^(series|CKPT|epoch|VAL|saved)|Error|Traceback'
log "wrong-description check"; python scripts/judge/ruler_wrong_description.py --module ruler_train_listwise3 --dir listwise_v3_10k --run v3_10k_wrong_description_check 2>&1 | grep -E '^(untrained|trained)|Error|Traceback' | cut -c1-1500
log "ALL_DONE"
