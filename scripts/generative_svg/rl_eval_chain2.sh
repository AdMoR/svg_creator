#!/bin/bash
cd /media/amor/data/code_dw/svg_drawer
P=.venv/bin/python
rm -rf data/checkpoints/coarse_v1/merged data/rl/eval_coarse/gen_coarse_v1.parquet data/rl/eval_coarse/scored_coarse_v1.parquet
$P scripts/generative_svg/rl_eval_coarse.py merge data/checkpoints/coarse_v1/final data/checkpoints/coarse_v1/merged > data/rl_eval_merge.log 2>&1 || exit 1
$P scripts/generative_svg/rl_eval_coarse.py gen coarse_v1 data/checkpoints/coarse_v1/merged > data/rl_eval_gen_coarse.log 2>&1
$P scripts/generative_svg/rl_eval_coarse.py score > data/rl_eval_score.log 2>&1
touch data/rl_eval2.done
