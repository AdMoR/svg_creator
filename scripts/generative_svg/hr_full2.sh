#!/usr/bin/env bash
# v2: evaluation at T=0.1 + repetition_penalty 1.05, n=1. Waits for the 10k SFT run, re-evaluates all models, then GRPO (best SFT by TRAIN-half score, and base).
cd /media/amor/data/code_dw/svg_drawer; PY=.venv/bin/python
while pgrep -f "svgd sft" >/dev/null; do sleep 30; done
[ -f data/checkpoints/sft_cs_10000/merged/config.json ] || { echo "sft 10k missing" > data/hr_full2.failed; exit 1; }
for m in base sft_1000 sft_5000; do [ -d data/hr/eval/$m ] && mv data/hr/eval/$m data/hr/eval/${m}_T0.7; done
ev() { # name model adapter
  $PY scripts/generative_svg/hr_eval.py gen $1 $2 ${3:-none} 1 0.1 1.05 > data/hr_gen_$1.log 2>&1
  $PY scripts/generative_svg/hr_eval.py judge $1 > data/hr_judge_$1.log 2>&1; }
ev base base
for n in 1000 5000 10000; do ev sft_$n data/checkpoints/sft_cs_$n/merged; done
BEST=$($PY - <<'P'
import pandas as pd
s={n:pd.read_parquet(f"data/hr/eval/sft_{n}/scored.parquet") for n in (1000,5000,10000)}
print(max(s,key=lambda n:s[n][s[n].split=="train"].score.mean()))   # chosen on the TRAIN half only
P
)
echo $BEST > data/hr_best_sft.txt
run() { $PY scripts/generative_svg/hr_grpo.py $2 $1 240 > data/hr_$1.log 2>&1; ev $1 $2 data/checkpoints/$1/checkpoint-240; }
run grpo_from_sft$BEST /media/amor/data/code_dw/svg_drawer/data/checkpoints/sft_cs_$BEST/merged
run grpo_from_base base
echo done > data/hr_full.done
