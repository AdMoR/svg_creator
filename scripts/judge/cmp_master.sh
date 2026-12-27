#!/bin/bash
# Full judge-comparison pipeline (unattended). Logs in data/judge_cmp/logs.
cd "$(dirname "$0")/../.."; export PYTHONPATH=src; PY=.venv/bin/python; LG=data/judge_cmp/logs
until [ -f data/judge_cmp/var/chain.done ]; do sleep 30; done
$PY -c "from svg_drawer.judge.compare.bench import build; [build(s) for s in ('train','test')]" > $LG/bench.log 2>&1
for st in describe match direct; do $PY scripts/judge/cmp_qwen4_idea3.py $st test 2 > $LG/q4_$st.log 2>&1; done
kill $(pgrep -x llama-server); sleep 15
for m in item_base item_var item_con list_img list_code; do $PY -m svg_drawer.judge.compare.train $m 3 > $LG/train_$m.log 2>&1; done
for j in v8 listzs_img listzs_code item_base item_var item_con list_img list_code q4_desc q4_direct; do $PY scripts/judge/cmp_grade.py $j test > $LG/grade_$j.log 2>&1; done
$PY scripts/judge/cmp_report.py test v8 listzs_img listzs_code item_base item_var item_con list_img list_code q4_desc q4_direct > $LG/report.log 2>&1
touch data/judge_cmp/master.done
