#!/bin/bash
# SFT on the SDK-annotated 50k (cleanest set), from base, 5 epochs, per-epoch adapter snapshots. Waits for the 10k continuation to free the GPU.
cd /media/amor/data/code_dw/svg_drawer
while pgrep -f "svgd sft" >/dev/null; do sleep 60; done
.venv/bin/svgd sft --data-file data/sft_cs/all50k.parquet --n-train 50000 --n-val 200 --epochs 5 --lr 1e-4 --bs 4 --accum 4 --max-svg-tokens 100000 --keep-epochs --out-name sft_cs_50k > data/sft_cs_50k.log 2>&1
