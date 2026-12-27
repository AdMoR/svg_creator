#!/bin/bash
cd /media/amor/data/code_dw/svg_drawer
B=https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/resolve/main
D=data/models/qwen4_gguf
rm -rf $D/UD-Q4_K_M $D/.cache
.venv/bin/python scripts/tools/pdl.py $B/mmproj-Qwen4-35B-A3B-F16.gguf $D/mmproj-Qwen4-35B-A3B-F16.gguf 4
.venv/bin/python scripts/tools/pdl.py $B/Qwen4-35B-A3B-AD-IQ2-Quality-v2.gguf $D/Qwen4-35B-A3B-AD-IQ2-Quality-v2.gguf 12
touch data/qwen4_dl.done
