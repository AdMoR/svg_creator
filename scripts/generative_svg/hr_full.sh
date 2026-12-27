#!/usr/bin/env bash
# Full v1 experiment on ColorSVG: wait for data -> base/reference eval -> SFT 1k/5k/10k + eval -> GRPO (best SFT, base) + eval.
cd /media/amor/data/code_dw/svg_drawer; PY=.venv/bin/python
while pgrep -f "scripts/generative_svg/hr_run.py annotate" >/dev/null; do sleep 30; done
$PY scripts/generative_svg/hr_run.py finalize > data/hr_finalize.log 2>&1
[ -f data/hr/eval/reference/scored.parquet ] || $PY scripts/generative_svg/hr_eval.py judge reference > data/hr_eval_reference.log 2>&1
$PY scripts/generative_svg/hr_eval.py gen base base none 2 0.7 > data/hr_gen_base.log 2>&1
$PY scripts/generative_svg/hr_eval.py judge base > data/hr_judge_base.log 2>&1
while [ ! -f data/sft_cs/all.parquet ]; do sleep 30; done
declare -A EP=([1000]=5 [5000]=3 [10000]=2)
for n in 1000 5000 10000; do
  .venv/bin/svgd sft --data-file data/sft_cs/all.parquet --n-train $n --n-val 200 --epochs ${EP[$n]} --lr 1e-4 --bs 4 --accum 4 --max-svg-tokens 100000 --out-name sft_cs_$n > data/sft_cs_$n.log 2>&1
  $PY scripts/generative_svg/hr_eval.py gen sft_$n data/checkpoints/sft_cs_$n/merged none 2 0.7 > data/hr_gen_sft_$n.log 2>&1
  $PY scripts/generative_svg/hr_eval.py judge sft_$n > data/hr_judge_sft_$n.log 2>&1
done
BEST=$($PY - <<'P'
import pandas as pd
s={n:pd.read_parquet(f"data/hr/eval/sft_{n}/scored.parquet") for n in (1000,5000,10000)}
print(max(s,key=lambda n:s[n][s[n].split=="train"].score.mean()))   # chosen on the TRAIN half only
P
)
echo $BEST > data/hr_best_sft.txt
run() { $PY scripts/generative_svg/hr_grpo.py $2 $1 240 > data/hr_$1.log 2>&1
  $PY scripts/generative_svg/hr_eval.py gen $1 $2 data/checkpoints/$1/checkpoint-240 2 0.7 > data/hr_gen_$1.log 2>&1
  $PY scripts/generative_svg/hr_eval.py judge $1 > data/hr_judge_$1.log 2>&1; }
run grpo_from_sft$BEST /media/amor/data/code_dw/svg_drawer/data/checkpoints/sft_cs_$BEST/merged
run grpo_from_base base
echo done > data/hr_full.done
