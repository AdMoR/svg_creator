#!/bin/bash
cd /media/amor/data/code_dw/svg_drawer
.venv/bin/svgd sft --data-file data/sft_cs/all.parquet --n-train 10000 --n-val 200 --epochs 2 --lr 5e-5 --bs 4 --accum 4 --max-svg-tokens 100000 --init-model data/checkpoints/sft_cs_10000/merged --out-name sft_cs_10000_ext > data/sft_cs_10000_ext.log 2>&1
