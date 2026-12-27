# Dataset pipeline (judge training data)

One **natural sample** = a human-made SVG (RULER paper or ColorSVG) + its prompt (instruction + rubric). 64,283 samples. Every stage keys on the sample id.
Library code: `src/svg_drawer/dataset/` (`samples.py`, `tagging/`, `pairs/`, `mix/`). Outputs: `data/dataset/`. Run from the repository root with `PYTHONPATH=src`.

| stage | folder | what it does | library | output |
|---|---|---|---|---|
| 0 | `0_sources/` | import RULER, write ColorSVG prompts + rubrics with the 27B | - | `data/ruler/paper_*.jsonl`, `data/ruler/csvg/drawings.jsonl` |
| 1 | `1_sample_tagging/` | tag each sample: colour class, shape bin, semantic category | `dataset.tagging` (`visual.py`, `semantic.py`) | `data/dataset/tags.jsonl`, `tagging_histograms.png` |
| 2 | `2_pair_generation/` | build (positive, negative) pairs per kind of negative | `dataset.pairs` (one `PairGenerator` subclass per kind) | `data/dataset/pairs/<kind>/` |
| 2 | `2_pair_generation/ladder/` | the ladder builders (series v1-v3, hard negatives by mining) used by the current training data | - | `data/ruler/series3/`, `data/ruler/hardneg/` |
| 3 | `3_dataset_mix/` | manifest (what each sample offers), report, figures; the mix itself is in the experiment config | `dataset.mix` (`series.py`, `manifest.py`) | `data/dataset/manifest.jsonl`, `manifest_report.md` |

## 1. Sample tagging
`1_sample_tagging/tag_samples.py [--device cuda]` (~2 min).
- `colour`: `bw` (no non-grey colour), `mono` (1), `few` (2-4), `multi` (5+); from the fill / stroke / stop colours of the SVG text.
- `shape_bin`: `1`, `2-4`, `5-9`, `10-19`, `20-39`, `40+` shapes (a path counts once per subpath). Bins set from the histograms.
- `semantic`: 14 categories, zero-shot with the local MiniLM sentence model on the concept (ColorSVG category or RULER item title) and
  the instruction; `semantic_confident` false when the best category is weak or close to the second (about half the samples).

## 2. Pair generation
`2_pair_generation/generate_pairs.py --list` / `--kind <kind> [--labeler 27b] [--limit N] [--param key=value]` (resumable).

| kind | negative | needs |
|---|---|---|
| `hard_edit` | smallest SVG edit (scramble, jitter, drop, stretch, cut, polygonize; bisection on a strength ladder) the 27B rejects; the strongest still-accepted edit is kept in meta | 27B server, `<path>` SVGs |
| `noise` | heavily corrupted copy of the natural SVG | - |
| `wrong_subject_matched` | another prompt's natural SVG with the same colour class / shape bin / dataset and a different semantic category | tags |
| `wrong_subject_single` | for single-shape samples (no ladder): another single-shape SVG, same colour class, clearly different concept | tags |
| `policy` | 27B-accepted vs 27B-rejected `coarse_v1` drawing of the same prompt | `build_policy_pairs.py` output |

A new kind = a subclass of `PairGenerator` (`name`, `needs_labeler`, `generate(sample, ctx) -> list[Pair] | Skip`) in `src/svg_drawer/dataset/pairs/`;
the runner handles resume, images, files and threads. `build_policy_pairs.py` recovers / labels the policy drawings (27B).

## 3. Dataset mix
`3_dataset_mix/build_manifest.py` writes the manifest and the counts by dataset / colour / shape bin / semantic category.
In an experiment config: `data.pair_kinds: [hard_edit, ...]` attaches pairs, `losses: {"pair_contrast:hard_edit": {weight: 1}}` trains on them,
`data.tag_filter` keeps tag values, `data.base_tag_shares` re-weights the base by one tag, `data.extra` adds strata as a share of the base.
Figures: `figure_policy_pairs.py` (policy-pair pipeline), `figure_pair_kinds.py` (examples of every generated kind).
