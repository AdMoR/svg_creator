#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
while [ ! -f data/judge_v7_train.done ]; do sleep 30; done
.venv/bin/python scripts/judge/judge_neg_eval.py data/checkpoints/judge_v6 data/checkpoints/judge_v7 > data/judge_neg_eval_v7.log 2>&1
.venv/bin/python scripts/generative_svg/hr_negscore.py grid_passk_sft grid_passk_base > data/hr_negscore_v7.log 2>&1
echo done > data/judge_neg_eval_v7.done
