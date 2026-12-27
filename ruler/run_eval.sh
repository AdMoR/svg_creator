#!/usr/bin/env bash
# Held-out eval (200 prompts x 2 samples) of base vs a trained run with the RULER judge: RUN=ruler_v1 bash ruler/run_eval.sh
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source ruler/env.sh; RUN="${RUN:-ruler_v1}"
bash ruler/judge_server.sh || exit 1
M="$ROOT/data/ruler/$RUN/final_merged"; [ -d "$M" ] || M="$ROOT/data/ruler/$RUN/final"
uv run python scripts/generative_svg/ruler_eval.py --models base=Qwen/Qwen3.5-0.8B "$RUN=$M" --out "data/ruler/eval_$RUN" "$@"
