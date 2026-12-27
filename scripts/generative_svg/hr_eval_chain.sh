#!/usr/bin/env bash
cd /media/amor/data/code_dw/svg_drawer; PY=.venv/bin/python
$PY scripts/generative_svg/hr_eval.py judge reference > data/hr_eval_reference.log 2>&1
$PY scripts/generative_svg/hr_eval.py gen base base none 2 0.7 > data/hr_gen_base.log 2>&1
$PY scripts/generative_svg/hr_eval.py judge base > data/hr_judge_base.log 2>&1
for n in 50 100 204; do
  $PY scripts/generative_svg/hr_eval.py gen sft_$n data/checkpoints/sft_is_$n/merged none 2 0.7 > data/hr_gen_sft_$n.log 2>&1
  $PY scripts/generative_svg/hr_eval.py judge sft_$n > data/hr_judge_sft_$n.log 2>&1
done
echo done > data/hr_eval_chain.done
