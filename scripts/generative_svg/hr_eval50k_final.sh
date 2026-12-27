#!/usr/bin/env bash
# Final SFT 50k model on the same 120 train-half prompts and 3 sampling settings as the epoch-2 check.
cd "$(dirname "$0")/../.."
set -e
.venv/bin/python scripts/generative_svg/hr_grid.py gen sft50k_final data/checkpoints/sft_cs_50k/merged data/hr/grid/sft50k_final.json > data/hr/grid/sft50k_final.gen.log 2>&1
.venv/bin/python scripts/generative_svg/hr_eval.py judge grid_sft50k_final > data/hr/grid/sft50k_final.judge.log 2>&1
.venv/bin/python scripts/generative_svg/hr_svgcheck.py grid_sft50k_final > data/hr/grid/sft50k_final.check.log 2>&1
