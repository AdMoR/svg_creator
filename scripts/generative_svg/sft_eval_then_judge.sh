#!/usr/bin/env bash
set -u
cd /media/amor/data/code_dw/svg_drawer; PY=.venv/bin/python
SVGD_CONFIG=configs/sft_v1.yaml $PY scripts/generative_svg/p6_stage.py gen sft data/checkpoints/sft_v1/adapter > data/p6_gen_sft.log 2>&1
$PY scripts/generative_svg/p6_stage.py judge sft data/checkpoints/judge_v3 > data/p6_judge_sft.log 2>&1
.venv/bin/svgd judge-train v4 --epochs 2 --out-name judge_v4 > data/judge_v4.log 2>&1
echo done > data/judge_v4.done
