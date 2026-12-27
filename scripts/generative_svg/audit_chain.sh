#!/usr/bin/env bash
# Generate + judge-score test outputs for runs 3/4, then start the teacher, score, stop teacher.
set -u
cd /media/amor/data/code_dw/svg_drawer; PY=.venv/bin/python
$PY scripts/generative_svg/p6_stage.py gen run3 data/checkpoints/grpo-20261123-210329/checkpoint-240 > data/p6_gen3.log 2>&1
$PY scripts/generative_svg/p6_stage.py judge run3 data/checkpoints/judge_v2 > data/p6_judge3.log 2>&1
$PY scripts/generative_svg/p6_stage.py gen run4 data/checkpoints/grpo-20261124-000409/checkpoint-240 > data/p6_gen4.log 2>&1
$PY scripts/generative_svg/p6_stage.py judge run4 data/checkpoints/judge_v3 > data/p6_judge4.log 2>&1
scripts/generative_svg/serve_teacher.sh 2
for i in $(seq 1 120); do curl -sf http://127.0.0.1:8081/health >/dev/null && break; sleep 5; done
$PY scripts/generative_svg/p6_stage.py teacher run3 > data/p6_teacher3.log 2>&1
$PY scripts/generative_svg/p6_stage.py teacher run4 > data/p6_teacher4.log 2>&1
scripts/generative_svg/stop_teacher.sh
echo CHAIN_DONE > data/audit_chain.done
