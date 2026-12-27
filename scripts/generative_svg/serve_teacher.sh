#!/usr/bin/env bash
# Launch the teacher (Qwen3.8-27B IQ4_XS + mmproj) on llama-server. Port 8081 (8080 is nginx). PID -> data/teacher.pid.
# Usage: scripts/generative_svg/serve_teacher.sh [parallel_slots=2]   Stop with: scripts/generative_svg/stop_teacher.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
NP="${1:-2}"
SNAP="$(ls -d ~/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/*/ | head -1)"
GGUF="$(ls "$SNAP"/*IQ4_XS*.gguf | head -1)"
MMPROJ="$(ls "$SNAP"/*mmproj*F16*.gguf "$SNAP"/*mmproj*BF16*.gguf 2>/dev/null | head -1 || true)"
BIN=/media/amor/data/code_dw/llama.cpp/build/bin/llama-server
mkdir -p "$ROOT/data"
nohup "$BIN" -m "$GGUF" --mmproj "$MMPROJ" -ngl 99 -c $((8192 * NP)) -np "$NP" \
  --cache-type-k q8_0 --cache-type-v q8_0 --host 127.0.0.1 --port 8081 --jinja \
  > "$ROOT/data/teacher.log" 2>&1 &
echo $! > "$ROOT/data/teacher.pid"
echo "teacher pid $(cat "$ROOT/data/teacher.pid"), log data/teacher.log"
