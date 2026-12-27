#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
while [ ! -f data/judge_v8_train.done ]; do sleep 30; done
.venv/bin/python scripts/judge/judge_tier_eval.py data/checkpoints/judge_v7 data/checkpoints/judge_v8 > data/judge_tier_eval.log 2>&1
.venv/bin/python scripts/judge/judge_neg_eval.py data/checkpoints/judge_v8 > data/judge_neg_eval_v8.log 2>&1
echo done > data/judge_v8_eval.done
