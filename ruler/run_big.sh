#!/usr/bin/env bash
# Big run: 50 % of ColorSVG train (27B writes the tasks) + all unused paper drawings -> v2/v3 series (27B) -> hard negatives -> early-stopping training -> policy gate.
# Every stage is resumable: rerun this script after a crash. Log: data/ruler/big/run_big.log. Stage 1 may already be running (pid in data/ruler/csvg/rubrics.pid): it is waited for.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source .venv/bin/activate; source ruler/env.sh; export MLFLOW_DISABLE_AGENT_HINT=1 MLFLOW_TRACKING_URI=http://127.0.0.1:5000
log(){ echo "$(date '+%F %T') $*"; }
judge_down(){ [ -f data/ruler/judge.pid ] && kill "$(cat data/ruler/judge.pid)" 2>/dev/null; rm -f data/ruler/judge.pid; sleep 20; }
mkdir -p data/ruler/big
log "stage 0: unused paper drawings"; [ -f data/ruler/series/extra_rest.jsonl ] || python scripts/dataset/2_pair_generation/ladder/ruler_series_extra_rest.py || exit 1; wc -l data/ruler/series/extra_rest.jsonl
log "stage 1: ColorSVG tasks"
if [ -f data/ruler/csvg/rubrics.pid ] && kill -0 "$(cat data/ruler/csvg/rubrics.pid)" 2>/dev/null; then while kill -0 "$(cat data/ruler/csvg/rubrics.pid)" 2>/dev/null; do sleep 60; done; fi
curl -s http://127.0.0.1:8098/health | grep -q ok || { judge_down; PAR=4 SLOT_CTX=2560 bash ruler/judge_server.sh || exit 1; }
python scripts/dataset/0_sources/ruler_csvg_rubrics.py --frac 0.5 --par 4 >> data/ruler/csvg/rubrics.log 2>&1; tail -1 data/ruler/csvg/rubrics.log; wc -l data/ruler/csvg/drawings.jsonl
log "stage 2: series v2 + v3 (27B)"
judge_down; PAR=2 SLOT_CTX=8192 bash ruler/judge_server.sh || exit 1
for k in 1 2; do python scripts/dataset/2_pair_generation/ladder/ruler_series2.py 2>&1 | grep -E "series todo|done in|error" | tail -3; done
for k in 1 2; do python scripts/dataset/2_pair_generation/ladder/ruler_series3.py 2>&1 | grep -E "series todo|done in|error" | tail -3; done
judge_down; wc -l data/ruler/series2/series.jsonl data/ruler/series3/series.jsonl
log "stage 3: hard negatives for the new series"
python scripts/dataset/2_pair_generation/ladder/ruler_hardneg.py gen --tag coarse2 --skip-tags coarse --n 4 2>&1 | grep --line-buffered -E '^gen|Error|Traceback'
python scripts/dataset/2_pair_generation/ladder/ruler_hardneg.py score --tags coarse2 2>&1 | grep --line-buffered -E '^score|Error|Traceback'
PAR=2 SLOT_CTX=4096 bash ruler/judge_server.sh || exit 1
python scripts/dataset/2_pair_generation/ladder/ruler_hardneg.py pick --tags coarse2 --max-p27 0.1 2>&1 | tail -2; judge_down
log "stage 4: training with early stopping"
for k in 1 2 3 4 5; do
  [ -f data/ruler/big/big_v6/result.json ] && break
  python scripts/judge/ruler_train_listwise6.py --name big_v6 2>&1 | grep --line-buffered -E '^(series|EVAL|STOP|DONE|RESUMED|ep [0-9.]+ step [0-9]*00 )|Error|Traceback'; sleep 30
done
[ -f data/ruler/big/big_v6/result.json ] || { log "no result, stopping"; exit 1; }
log "stage 5: policy gate"
rm -rf data/ruler/rl08/eval/before_big; cp -r data/ruler/rl08/eval/before data/ruler/rl08/eval/before_big
JUDGE08_ADAPTER=$ROOT/data/ruler/big/big_v6/adapter python scripts/generative_svg/ruler_rl08.py score --tag before_big 2>&1 | grep -E '^SUMMARY|Error|Traceback' | cut -c1-900
python scripts/generative_svg/ruler_gate_report.py before_big
log "ALL_DONE"
