#!/usr/bin/env bash
cd /media/amor/data/code_dw/svg_drawer
for n in 50 100 204; do
  .venv/bin/svgd sft --data-file data/sft_is/all.parquet --n-train $n --n-val 30 --epochs 10 --lr 1e-4 --bs 4 --accum 2 --max-svg-tokens 1400 --out-name sft_is_$n > data/sft_is_$n.log 2>&1
done
echo done > data/sft_is.done
