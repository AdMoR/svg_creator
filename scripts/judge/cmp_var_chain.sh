#!/bin/bash
cd "$(dirname "$0")/../.."; export PYTHONPATH=src
.venv/bin/python scripts/judge/cmp_make_variations.py test 40 2 > data/judge_cmp/logs/var_test.log 2>&1
.venv/bin/python scripts/judge/cmp_make_variations.py train 100 2 > data/judge_cmp/logs/var_train.log 2>&1
touch data/judge_cmp/var/chain.done
