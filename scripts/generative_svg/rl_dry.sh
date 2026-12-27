#!/bin/bash
cd /media/amor/data/code_dw/svg_drawer
rm -f data/mlflow_dry.db
export MLFLOW_TRACKING_URI=sqlite:////media/amor/data/code_dw/svg_drawer/data/mlflow_dry.db TRL_EXPERIMENTAL_SILENCE=1
.venv/bin/python scripts/generative_svg/rl_coarse.py data/checkpoints/sft_cs_50k/merged "$1" ${2:-3} ${3:-4} ${4:-8} > data/rl_$1.log 2>&1
touch data/rl_$1.done
