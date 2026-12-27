#!/usr/bin/env bash
cd /media/amor/data/code_dw/svg_drawer; PY=.venv/bin/python
$PY scripts/generative_svg/hr_grid.py run base base > data/hr_grid_base.log 2>&1
$PY scripts/generative_svg/hr_grid.py run sft_10000 data/checkpoints/sft_cs_10000/merged > data/hr_grid_sft10000.log 2>&1
echo done > data/hr_grid.done
