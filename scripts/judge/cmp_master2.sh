#!/bin/bash
# Scale-up: test split = all 500 samples (variations for SVGs <= 18k chars), Qwen4 judges on the first 150. Judges are NOT retrained.
cd "$(dirname "$0")/../.."; export PYTHONPATH=src; PY=.venv/bin/python; LG=data/judge_cmp/logs
kill $(pgrep -x llama-server); sleep 10
(CTX=32768 PAR=2 EXTRA="--n-cpu-moe 30" MODEL=Qwen4-35B-A3B-AD-Q4-Quality.gguf nohup bash scripts/tools/qwen4_server.sh > $LG/qwen4b.log 2>&1 &)
until curl -s http://127.0.0.1:8099/health | grep -q ok; do sleep 5; done
$PY scripts/judge/cmp_make_variations.py test 500 2 > $LG/var_test2.log 2>&1
$PY -c "from svg_drawer.judge.compare.bench import build; build('test')" > $LG/bench2.log 2>&1
for st in describe match direct; do $PY scripts/judge/cmp_qwen4_idea3.py $st test 2 > $LG/q4b_$st.log 2>&1; done
kill $(pgrep -x llama-server); sleep 15
J="v8 listzs_img listzs_code item_base item_var item_con list_img list_code"
for j in $J q4_desc q4_direct; do $PY scripts/judge/cmp_grade.py $j test > $LG/grade2_$j.log 2>&1; done
TAG=test500_cheap $PY scripts/judge/cmp_report.py test $J > $LG/report500.log 2>&1
TAG=test150_with_qwen4 $PY scripts/judge/cmp_report.py test $J q4_desc q4_direct > $LG/report150.log 2>&1
touch data/judge_cmp/master2.done
