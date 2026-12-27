#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
.venv/bin/svgd judge-train v8 --epochs 2 --lr 5e-5 --out-name judge_v8 --init-adapter data/checkpoints/judge_v7 > data/judge_v8_train.log 2>&1
echo done > data/judge_v8_train.done
