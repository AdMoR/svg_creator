#!/usr/bin/env bash
cd /media/amor/data/code_dw/svg_drawer; PY=.venv/bin/python
run() { # name policy
  $PY scripts/generative_svg/hr_grpo.py $2 $1 240 > data/hr_$1.log 2>&1
  $PY scripts/generative_svg/hr_eval.py gen $1 $2 data/checkpoints/$1/checkpoint-240 2 0.7 > data/hr_gen_$1.log 2>&1
  $PY scripts/generative_svg/hr_eval.py judge $1 > data/hr_judge_$1.log 2>&1
}
run grpo_from_sft204 /media/amor/data/code_dw/svg_drawer/data/checkpoints/sft_is_204/merged
run grpo_from_base base
echo done > data/hr_grpo_chain.done
