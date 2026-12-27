#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
G=data/hr/grid
.venv/bin/python scripts/generative_svg/hr_passk.py gen passk_sft data/checkpoints/sft_cs_50k/merged $G/passk_sft.json > $G/passk_sft.gen.log 2>&1
.venv/bin/python scripts/generative_svg/hr_eval.py judge grid_passk_sft > $G/passk_sft.judge.log 2>&1
.venv/bin/python scripts/generative_svg/hr_passk.py gen passk_base base $G/passk_base.json > $G/passk_base.gen.log 2>&1
.venv/bin/python scripts/generative_svg/hr_eval.py judge grid_passk_base > $G/passk_base.judge.log 2>&1
echo done > $G/passk.done
