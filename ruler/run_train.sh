#!/usr/bin/env bash
# Start the judge, optionally smoke-test it, run GRPO (auto-resumes from the last checkpoint after a crash), merge the LoRA.
# env: RUN (default ruler_v1), STEPS (200), PPS prompts per step (16), GROUP (8), SMOKE_ONLY=1 (judge check only), FULL_FT=1, EXTRA="--lr ...".
#   pilot (30 steps, timing and reward spread):  RUN=pilot STEPS=30 bash ruler/run_train.sh
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source ruler/env.sh
RUN="${RUN:-ruler_v1}"; STEPS="${STEPS:-200}"; PPS="${PPS:-16}"; GROUP="${GROUP:-8}"; OUT=data/ruler
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRL_EXPERIMENTAL_SILENCE=1
bash ruler/judge_server.sh || exit 1
uv run python scripts/generative_svg/ruler_smoke.py || { echo "smoke test failed"; exit 1; }
[ "${SMOKE_ONLY:-0}" = 1 ] && exit 0
for try in 1 2 3 4 5; do
  uv run python scripts/generative_svg/ruler_train.py --run "$RUN" --steps "$STEPS" --prompts-per-step "$PPS" --group "$GROUP" ${FULL_FT:+--full-ft} ${EXTRA:-} >> "$OUT/$RUN.log" 2>&1 && break
  echo "=== crashed (try $try), resuming ===" >> "$OUT/$RUN.log"; sleep 30
done
if [ -d "$OUT/$RUN/final" ] && [ -z "${FULL_FT:-}" ]; then uv run python scripts/generative_svg/ruler_merge.py "$OUT/$RUN/final" "$OUT/$RUN/final_merged"; fi
touch "$OUT/$RUN.done"; echo "finished: $OUT/$RUN (log $OUT/$RUN.log)"
