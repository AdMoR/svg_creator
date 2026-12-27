#!/usr/bin/env bash
# After the v3 series build: stop the 27B, smoke-test the training script, train 3 epochs (MLflow :5000), then the wrong-description check.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source .venv/bin/activate; export PYTHONPATH=src MLFLOW_DISABLE_AGENT_HINT=1 MLFLOW_TRACKING_URI=http://127.0.0.1:5000
log(){ echo "$(date '+%F %T') $*"; }
until grep -q BUILD_DONE data/ruler/series3/build.log; do sleep 30; done
[ -f data/ruler/judge.pid ] && kill "$(cat data/ruler/judge.pid)" 2>/dev/null; rm -f data/ruler/judge.pid; sleep 15
log "smoke"; python scripts/judge/ruler_train_listwise3.py --limit 8 --epochs 1 --n-val 10 --name smoke --out data/ruler/pairjudge/listwise_v3_smoke 2>&1 | grep -E '^(series|CKPT best)|Error|Traceback' || { log "smoke failed"; exit 1; }
python - <<'P'
import mlflow; mlflow.set_tracking_uri("http://127.0.0.1:5000"); c=mlflow.MlflowClient()
for r in mlflow.search_runs(experiment_names=["svg_drawer/judge_listwise_v2"],output_format="list"):
    if r.info.run_name=="smoke": c.delete_run(r.info.run_id)
P
rm -rf data/ruler/pairjudge/listwise_v3_smoke
log "train"; python scripts/judge/ruler_train_listwise3.py 2>&1 | grep --line-buffered -E '^(series|CKPT|epoch|VAL|saved)|Error|Traceback'
log "wrong-description check"; python scripts/judge/ruler_wrong_description.py --module ruler_train_listwise3 --dir listwise_v3 --run v3_wrong_description_check 2>&1 | grep -E '^(untrained|trained)|Error|Traceback' | cut -c1-1500
log "ALL_DONE"
