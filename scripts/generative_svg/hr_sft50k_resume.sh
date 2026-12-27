#!/usr/bin/env bash
# Resume the 50k SFT from the end of epoch 2 on the set with empty path segments removed (same format, 1 decimal).
cd "$(dirname "$0")/../.."
.venv/bin/svgd sft --data-file data/sft_cs/all50k_clean.parquet --n-train 50000 --n-val 200 --epochs 5 --lr 1e-4 --bs 4 --accum 4 \
  --max-svg-tokens 100000 --keep-epochs --out-name sft_cs_50k \
  --resume-adapter data/checkpoints/sft_cs_50k/adapter_ep2 --start-epoch 2 > data/sft_cs_50k_resume.log 2>&1
