#!/usr/bin/env bash
# Full-scale relative-negative experiment on the local GPU. Resumable: finished steps leave a marker in data/ruler/full/done/; re-run to continue.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source .venv/bin/activate; export PYTHONPATH=src RULER_SET="${RULER_SET:-full}"
D=data/ruler/$RULER_SET; mkdir -p $D/done $D/logs
log(){ echo "$(date '+%F %T') $*"; }
step(){ n=$1; shift; [ -f $D/done/$n ] && return 0; log "start $n"; if "$@" >> $D/logs/$n.log 2>&1; then touch $D/done/$n; log "done $n"; else log "FAILED $n"; return 1; fi; }
judge_up(){ PAR=2 SLOT_CTX=5120 bash ruler/judge_server.sh || PAR=2 SLOT_CTX=4096 bash ruler/judge_server.sh; }
judge_down(){ P=$(pgrep -f "llama-server.*--port 809[8]"); [ -n "$P" ] && kill $P; sleep 10; }
[ -f $D/drawings.jsonl ] || python scripts/generative_svg/ruler_full_set.py --n-train 1000 || exit 1
step server judge_up || exit 1; rm -f $D/done/server; judge_up >/dev/null || exit 1
step build python scripts/judge/ruler_harness_build.py run --builder qwen27 || exit 1
step render python scripts/judge/ruler_harness_build.py render --builder qwen27 || exit 1
step check python scripts/judge/ruler_negatives.py || exit 1
step judge27 python scripts/judge/ruler_eval_pairjudge.py --q27 || log "continuing without the 27B judge result"
judge_down
for v in "v3 0" "v4 0.3"; do set -- $v
  step train_$1 python scripts/judge/ruler_train_pairjudge.py --builder qwen27 --epochs 2 --wrong-rubric --anchor 0.5 --within $2 --out data/ruler/pairjudge/${RULER_SET}_$1 || continue
  step eval_$1 python scripts/judge/ruler_eval_pairjudge.py --adapter data/ruler/pairjudge/${RULER_SET}_$1/adapter
done
log ALL_DONE
