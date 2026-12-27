#!/usr/bin/env bash
# v4: hard negatives (policy drawings the v3_10k judge accepts and the 27B rejects) for the 10k series -> train 1 epoch -> wrong-description check -> GRPO gate on the 480 "before" drawings.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source .venv/bin/activate; export PYTHONPATH=src MLFLOW_DISABLE_AGENT_HINT=1 MLFLOW_TRACKING_URI=http://127.0.0.1:5000
log(){ echo "$(date '+%F %T') $*"; }
judge_down(){ [ -f data/ruler/judge.pid ] && kill "$(cat data/ruler/judge.pid)" 2>/dev/null; rm -f data/ruler/judge.pid; sleep 15; }
H=data/ruler/hardneg
log "gen"; python scripts/dataset/2_pair_generation/ladder/ruler_hardneg.py gen --tag coarse --n 4 2>&1 | grep --line-buffered -E '^gen|Error|Traceback'
log "score"; python scripts/dataset/2_pair_generation/ladder/ruler_hardneg.py score --tags coarse 2>&1 | grep --line-buffered -E '^score|Error|Traceback' || exit 1
PAR=2 SLOT_CTX=4096 bash ruler/judge_server.sh || exit 1
log "pick"; python scripts/dataset/2_pair_generation/ladder/ruler_hardneg.py pick --tags coarse --max-p27 0.1 || { judge_down; exit 1; }
judge_down
log "train"; python scripts/judge/ruler_train_listwise4.py --epochs 1 --ckpt-every 400 --name v4_hardneg_10k --out data/ruler/pairjudge/listwise_v4 2>&1 | grep --line-buffered -E '^(series|CKPT|epoch|VAL|saved)|Error|Traceback'
[ -f data/ruler/pairjudge/listwise_v4/adapter/adapter_model.safetensors ] || { log "no adapter, stopping"; exit 1; }
log "wrong-description check"; python scripts/judge/ruler_wrong_description.py --module ruler_train_listwise4 --dir listwise_v4 --run v4_wrong_description_check 2>&1 | grep -E '^(untrained|trained)|Error|Traceback' | cut -c1-1500
log "gate"; rm -rf data/ruler/rl08/eval/before_v4; cp -r data/ruler/rl08/eval/before data/ruler/rl08/eval/before_v4
JUDGE08_ADAPTER=$ROOT/data/ruler/pairjudge/listwise_v4/adapter python scripts/generative_svg/ruler_rl08.py score --tag before_v4 2>&1 | grep -E '^SUMMARY|Error|Traceback'
python scripts/generative_svg/ruler_gate_report.py before; python scripts/generative_svg/ruler_gate_report.py before_v4
log "ALL_DONE"
