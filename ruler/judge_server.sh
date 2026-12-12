#!/usr/bin/env bash
# Start the judge (Qwen3.8-27B IQ4_XS + vision projector) on llama.cpp. Port 8098, PID in data/ruler/judge.pid, log data/ruler/judge.log.
# env: PAR (parallel slots, default 16), SLOT_CTX (tokens per slot, default 4096). KV cache is q8_0.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; source "$ROOT/ruler/env.sh"; mkdir -p "$ROOT/data/ruler"
PAR="${PAR:-16}"; SLOT_CTX="${SLOT_CTX:-4096}"
if curl -s http://127.0.0.1:8098/health | grep -q ok; then echo "judge already up"; exit 0; fi
nohup "$LLAMA_SERVER" -m "$JUDGE_GGUF" --mmproj "$JUDGE_MMPROJ" -ngl 99 -c $((SLOT_CTX * PAR)) -np "$PAR" -fa on \
  --cache-type-k q8_0 --cache-type-v q8_0 --host 127.0.0.1 --port 8098 --jinja > "$ROOT/data/ruler/judge.log" 2>&1 &
echo $! > "$ROOT/data/ruler/judge.pid"
for i in $(seq 1 120); do curl -s http://127.0.0.1:8098/health | grep -q ok && { echo "judge up (pid $(cat "$ROOT/data/ruler/judge.pid"), $PAR slots)"; nvidia-smi --query-gpu=memory.used --format=csv,noheader; exit 0; }; sleep 3; done
echo "judge did not come up, see data/ruler/judge.log"; exit 1
