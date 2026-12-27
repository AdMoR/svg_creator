#!/bin/bash
cd /media/amor/data/code_dw/svg_drawer
B=https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/resolve/main
.venv/bin/python scripts/tools/pdl.py $B/Qwen4-35B-A3B-AD-Q4-Quality.gguf data/models/qwen4_gguf/Qwen4-35B-A3B-AD-Q4-Quality.gguf 12
touch data/qwen4_q4.done
