#!/bin/bash
# 18 h coarse GRPO run, auto-resumes from the latest checkpoint (saved every 50 steps) after a crash. usage: rl_coarse_run.sh [run_name] [max_steps]
cd /media/amor/data/code_dw/svg_drawer
RUN=${1:-coarse_v1}; STEPS=${2:-340}
export MLFLOW_TRACKING_URI=sqlite:////media/amor/data/code_dw/svg_drawer/data/mlflow_coarse.db TRL_EXPERIMENTAL_SILENCE=1
for try in 1 2 3 4 5; do
  .venv/bin/python scripts/generative_svg/rl_coarse.py data/checkpoints/sft_cs_50k/merged $RUN $STEPS 4 8 >> data/rl_$RUN.log 2>&1 && break
  echo "=== crashed (try $try), resuming ===" >> data/rl_$RUN.log; sleep 30
done
touch data/rl_$RUN.done
