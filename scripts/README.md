# Scripts

Run from the repository root (`PYTHONPATH=src .venv/bin/python scripts/<folder>/<script>`). Paths inside the scripts are relative to the repository root.

| folder | content |
|---|---|
| `dataset/` | judge dataset pipeline in stages: `0_sources/` (import, rubrics), `1_sample_tagging/`, `2_pair_generation/` (pair generators, policy pairs, `ladder/` builders), `3_dataset_mix/` (manifest, report, figures); see `dataset/README.md` |
| `judge/` | judge training and evaluation: judge trainers (`ruler_train_pairjudge.py`, `ruler_train_listwise3..7.py`), grids (`ruler_grid*.py`), judge comparison (`cmp_*`), older pointwise judge (`judge_*`, `build_judge_v*_data.py`), probes |
| `judge/archive/` | superseded trainers kept for reference (listwise v1, v2) |
| `generative_svg/` | the SVG policy: SFT and rubric data (`hr_*`), GRPO (`rl_*`, `ruler_rl08.py`, `ruler_train.py`), policy evaluation, teacher server |
| `site/` | data for the GitHub page |
| `tools/` | downloads and model servers |

New judge experiments should use the framework in `src/svg_drawer/judge/experiment/` (configs in `configs/judge/`) instead of a new `ruler_train_listwiseN.py`.

Source packages: `svg_drawer.dataset` (samples, tagging, pairs, mix), `svg_drawer.judge` (pointwise judge, compare, data, hrubric, noise, experiment), `svg_drawer.generative_svg` (sft, teacher, rl), `svg_drawer.common` (config, seeds, eval, tracking).
