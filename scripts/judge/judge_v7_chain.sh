#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
.venv/bin/svgd judge-train v7 --epochs 2 --lr 1e-4 --out-name judge_v7 > data/judge_v7_train.log 2>&1
echo done > data/judge_v7_train.done
