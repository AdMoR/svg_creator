#!/bin/bash
cd /media/amor/data/code_dw/svg_drawer
P=.venv/bin/python
$P scripts/generative_svg/rl_eval_coarse.py gen coarse_v1 data/checkpoints/coarse_v1/merged > data/rl_eval_gen_coarse.log 2>&1
$P scripts/generative_svg/rl_eval_coarse.py score > data/rl_eval_score.log 2>&1
touch data/rl_eval3.done
