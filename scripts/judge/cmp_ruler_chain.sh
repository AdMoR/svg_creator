#!/bin/bash
# RULER-style judge: rubric generation -> grading -> report (DeepSeek via OpenRouter; BACKEND=qwen4 needs the local server)
cd "$(dirname "$0")/../.."; export PYTHONPATH=src; PY=.venv/bin/python; LG=data/judge_cmp/logs
$PY scripts/judge/cmp_ruler.py rubric 8 > $LG/ruler_rubric.log 2>&1
$PY scripts/judge/cmp_ruler.py grade 8 > $LG/ruler_grade.log 2>&1
$PY scripts/judge/cmp_ruler.py report > $LG/ruler_report.log 2>&1
touch data/judge_cmp/ruler_ds.done
