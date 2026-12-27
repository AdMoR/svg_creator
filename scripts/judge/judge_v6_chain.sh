#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
while [ ! -f data/judge_v5_eval.done ]; do sleep 30; done
.venv/bin/svgd judge-train v6 --epochs 2 --lr 1e-4 --out-name judge_v6 > data/judge_v6_train.log 2>&1
echo done > data/judge_v6_train.done
