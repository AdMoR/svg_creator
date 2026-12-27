#!/bin/bash
cd /media/amor/data/code_dw/svg_drawer
D=data/models/qwen4_gguf
exec ../llama.cpp/build/bin/llama-server -m $D/${MODEL:-Qwen4-35B-A3B-AD-IQ2-Quality-v2.gguf} --mmproj $D/mmproj-Qwen4-35B-A3B-F16.gguf \
  -ngl 99 -c ${CTX:-8192} --port 8099 --parallel ${PAR:-4} --jinja ${EXTRA}
