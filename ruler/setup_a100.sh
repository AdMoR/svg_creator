#!/usr/bin/env bash
# One-time setup of the A100 machine (Ubuntu + NVIDIA driver + CUDA toolkit). Run from the repo root: bash ruler/setup_a100.sh
# Installs: uv + Python env (torch, trl, vllm, peft), llama.cpp built with CUDA (pinned), and downloads the policy and judge weights
# from Hugging Face, and converts the paper's public rubric dataset (set HF_TOKEN only if a repo needs it). Safe to re-run: every step skips what exists.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
LLAMA_DIR="${LLAMA_DIR:-$ROOT/../llama.cpp}"; LLAMA_COMMIT=0a069810e605f3d5486bfea489164dba46647614   # build the judge was tested with
MODELS="${MODELS:-$ROOT/models}"
echo "== 1/6 checks"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
command -v nvcc >/dev/null || { echo "nvcc not found: install the CUDA toolkit (12.x) and re-run (llama.cpp needs it)"; exit 1; }
for p in git cmake curl; do command -v $p >/dev/null || { echo "missing $p: sudo apt-get install -y build-essential cmake git curl libcairo2"; exit 1; }; done
echo "== 2/6 python env"; command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
uv sync --extra gpu --extra vllm
echo "== 3/6 llama.cpp (CUDA, commit ${LLAMA_COMMIT:0:9})"
if [ ! -x "$LLAMA_DIR/build/bin/llama-server" ]; then
  [ -d "$LLAMA_DIR/.git" ] || git clone https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
  git -C "$LLAMA_DIR" fetch --quiet origin "$LLAMA_COMMIT" 2>/dev/null || true; git -C "$LLAMA_DIR" checkout --quiet "$LLAMA_COMMIT"
  cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA_FA_ALL_QUANTS=ON
  cmake --build "$LLAMA_DIR/build" --config Release -j"$(nproc)" --target llama-server
fi
echo "== 4/6 weights (policy ~1.8 GB, judge ~15.3 GB)"
uv run python - <<PY
import os
from huggingface_hub import snapshot_download, hf_hub_download
snapshot_download("Qwen/Qwen3.5-0.8B")                                   # policy (HF cache)
d = "$MODELS/qwen3.8-27b"; os.makedirs(d, exist_ok=True)
for f in ("Qwen3.8-27B-UD-IQ4_XS.gguf", "mmproj-F16.gguf"):               # judge (4-bit LLM + fp16 vision projector)
    hf_hub_download("unsloth/Qwen3.8-27B-GGUF", f, local_dir=d)
print("downloaded to", d)
PY
echo "== 5/6 paper rubric dataset (hangyuran/RULER, ~103 MB) -> data/ruler/paper_{train,eval}.jsonl"
uv run python scripts/dataset/0_sources/ruler_import_paper.py
echo "== 6/6 env file"
cat > "$ROOT/ruler/env.sh" <<ENV
export LLAMA_SERVER="$LLAMA_DIR/build/bin/llama-server"
export JUDGE_GGUF="$MODELS/qwen3.8-27b/Qwen3.8-27B-UD-IQ4_XS.gguf"
export JUDGE_MMPROJ="$MODELS/qwen3.8-27b/mmproj-F16.gguf"
export JUDGE_URL="http://127.0.0.1:8098/v1/chat/completions"
export PYTHONPATH="$ROOT/src"
ENV
echo "done. next: bash ruler/run_train.sh   (smoke test first: SMOKE_ONLY=1 bash ruler/run_train.sh)"
