# Judge experiment framework

Config-driven training of the 0.8B readability judge (Qwen3.5-0.8B + LoRA, score = P(yes) on rubric item 1).
An experiment is a YAML file. Changing the loss mix, the data mix or the optimiser does not need code changes.

```bash
# one run (MLflow server on 127.0.0.1:5000; falls back to data/judge_cmp/mlflow.db when the server is down)
PYTHONPATH=src .venv/bin/python -m svg_drawer.judge.experiment.run configs/judge/reference.yaml name=my_run losses.calibration.weight=0.5
PYTHONPATH=src .venv/bin/python -m svg_drawer.judge.experiment.run configs/judge/reference.yaml --smoke      # 2-minute end-to-end check
PYTHONPATH=src .venv/bin/python -m svg_drawer.judge.experiment.run configs/judge/reference.yaml --print-config
# several runs (resumable; finished runs are skipped)
PYTHONPATH=src .venv/bin/python -m svg_drawer.judge.experiment.grid configs/judge/grids/example_loss_balance.yaml
```

A config can `inherit: reference.yaml` and override only what changes. Unknown keys raise an error.

## Files

| file | role |
|---|---|
| `config.py` | `ExperimentConfig` (model, data, optim, eval, losses, metrics), YAML loading, `key=value` overrides |
| `gate.py` | policy-drawing gate (434 coarse_v1 drawings scored by the 27B) |
| (data) | series, strata, tags, pair kinds and the train / val mix live in `svg_drawer.dataset.mix.series` (dataset pipeline, `scripts/dataset/`) |
| `model.py` | `Judge`: the VLM, prompt, LoRA, `z(image, rubric)` |
| `base.py` | `LossTerm`, `LossMixture`, `Metric` (`SeriesMetric`, `GateMetric`), `MetricSuite`: buffering + MLflow logging |
| `losses.py` / `metrics.py` | the registered loss terms and metrics |
| `trainer.py` | `Experiment`: loop, EMA, schedule, validation, early stopping, best checkpoint, resume, final evaluation, `result.json` |
| `tracking.py` | `Tracker` (MLflow) |
| `reporting.py` | example sheets and calibration figures |
| `grid.py` | runs a list of overrides of one base config |

## Adding a loss term or a metric

```python
class MyLoss(LossTerm):                    # in losses.py (or any module imported before the run)
    name = "my_loss"                       # config key and logged name
    def __init__(self, weight=1.0, margin=.1): super().__init__(weight); self.margin = margin
    def compute(self, x: Scored, ctx: Context): return F.relu(self.margin - x.p[-1])   # x.z logits, x.p P(yes), x.series levels/images/rubric

class MyMetric(SeriesMetric):              # per val/test series; GateMetric.value(p, q) for the policy gate
    name = "my_metric"
    def values(self, x): return {"": [float(x.p[-1])]}   # {suffix: observations}, averaged at each evaluation
```
Then add `my_loss: {weight: 1, margin: .2}` under `losses:` or `my_metric` under `metrics:`. The base class does the logging.

## Logged names

| key | content |
|---|---|
| `train/loss/<term>`, `val/loss/<term>`, `test/loss/<term>` | raw (unweighted) value of a loss term, mean since the last log |
| `<split>/loss_weighted/<term>` | weight x raw value |
| `<split>/loss/total` | sum of the weighted terms (the optimised quantity) |
| `<split>/<metric>[_<suffix>]` | evaluation metric, split in val / test / gate_select / gate_report |
| `val_<stratum>/<metric>`, `test_<stratum>/<metric>` | the same metrics restricted to one stratum (val_policy_pair, val_hard_negative, val_ladder_only) |
| `selection/score`, `selection/<split>.<metric>` | model-selection score (mean of the terms listed in `eval.selection`) and its terms |
| `final/<any of the above>` | evaluation of the kept weights at the end of the run |
| `best/<monitor>` | best value of the early-stopping / selection monitor |
| `optim/lr`, `optim/epoch`, `time/seconds` | schedule |

Params: the full config flattened (`optim.lr`, `losses.calibration.weight`, ...) plus `derived.*`. Artifacts: `config.yaml`, `splits.json`, `dataset_stats.json`, `result.json`, `examples/final/*.png`.

### Loss terms

| name | what it asks | old name (listwise5/7) |
|---|---|---|
| `listwise_rank` | strict order of the ladder (ListMLE); `normalize`, `temperature`, `subtract_floor` | rank / list |
| `level_pair_rank` | pairwise order between level groups (wrong subject < noise < primitive < parts < finished), ties inside a group; `order_parts`, `wrong_subject_below_noise`, `subtract_floor` | (new) |
| `style_matched_contrast` | policy drawing 27B accepted above the one it rejected, same prompt (1 extra forward) | (new) |
| `hard_negative_rank` | every positive level above the hard negative | part of rank (w_rank x w_hard) |
| `calibration` | P(yes) inside target +- tolerance, negatives capped | cal |
| `positive_floor` | finished drawing P(yes) >= min_score | nat |
| `negative_margin` | finished beats wrong subject / hard negative by margin | margin |
| `score_range` | series spans >= min_range | range |
| `adjacent_level_gap` | consecutive positive levels >= gap apart | adj |
| `wrong_instruction` | finished drawing under another instruction <= cap (1 extra forward) | mism |
| `color_invariance` | hue-shifted finished drawing keeps its score (1 extra forward) | recol |

`configs/judge/reference.yaml` reproduces the best loss-grid run (x3_w_adj); `tests/test_judge_experiment.py` checks that its loss equals the old `listwise7` loss.

### Metrics

| name | meaning | old name |
|---|---|---|
| `pair_accuracy` (+ `_detail`, `_noise`, `_across`, `_wrong_subject`) | ordered ladder pairs | all / detail / noise / across / wrong |
| `fully_ordered` | series with a perfect order | full |
| `hard_negative_accuracy` | positives above the hard negative | hard |
| `level_spearman` | per-series level vs score rank correlation | spearman |
| `calibration_mae` | mean abs. distance to the level target | cal_mae |
| `score_range` (+ `_ok`) | P(yes) span of a series (share >= .7) | range_mean / range_ge_0.7 |
| `negative_margin_ok` | finished - best negative >= .5 | margin_ok |
| `mean_score_<kind>` | mean P(yes) of noise / wrong_subject / primitive / finished / hard_negative | p_noise ... p_top, p_hard |
| `policy_pair_accuracy` | 27B-accepted policy drawings above the 27B-rejected one, same prompt | (new) |
| `mean_score_policy_pair_accepted` / `_rejected` | mean P(yes) of the two sides of the policy pairs | (new) |
| `spearman_vs_27b`, `auc_vs_27b`, `false_accept_rate`, `mean_score_policy` | gate: judge vs Qwen 27B on 434 policy drawings | gate spearman / auc / false_accept / p_mean |

## Floor of the ranking losses

`listwise_rank` and `level_pair_rank` subtract (default `subtract_floor: true`) the loss of a judge that hits the level targets exactly.
0 = orders as well as the target ladder, < 0 = separates the levels more than the targets. Constant shift: gradients unchanged.

## Policy pairs

`scripts/dataset/2_pair_generation/build_policy_pairs.py` recovers the policy drawings 27B accepted during hard-negative mining (data/ruler/hardneg/policy_accepted.jsonl,
9,997 series / 15,996 drawings; 6,986 series also have the rejected one). `configs/judge/policy_contrast.yaml` uses them as the main signal.

## Data sets and mix (grid parameter)

Each train series falls in one stratum, by the pair-based loss terms it can feed:

| stratum | series has | feeds | train pool | val (fixed) |
|---|---|---|---|---|
| `policy_pair` | hard negative + 27B-accepted policy drawings | `style_matched_contrast`, `hard_negative_rank`, ladder terms | 6,679 (base) | 300 |
| `hard_negative` | hard negative, no accepted policy drawing | `hard_negative_rank`, ladder terms | 25,960 (3.9x base) | 100 |
| `ladder_only` | no hard negative | ladder terms | 6,360 (0.95x base) | 100 |

- Validation: one fixed shuffle (Random(0)); per stratum the first `data.val_per_stratum[k]` series. Same for every run and seed, disjoint from every train set.
  Metrics are logged for the whole set (`val/...`) and per stratum (`val_policy_pair/...`, ...). Test = the 78 test series (only 7 policy pairs).
- Train, base mode (`data.extra` is a dict): base = `data.base_fraction` x every policy_pair train series; each extra stratum adds `share x base size`
  series, e.g. `extra: {hard_negative: .5, ladder_only: .25}`. Each stratum is read in one fixed order: a smaller share is a strict subset of a larger
  one, so two runs differ only by the series one adds. ColorSVG keeps its natural share. A share larger than the pool uses it whole (WARNING).
- Train, legacy mode (`data.extra: null`, reference.yaml): `n_train` series from the whole pool with `colorsvg_fraction`.
- `data.policy_positives_per_series`: accepted policy drawings per series per pass (more style pairs, 1 extra forward each).
- `data.keep_<kind>`: probability of keeping each image kind of a ladder (image-level mix).
- `optim.max_series`: fixed budget in series seen (equal compute across mixes) instead of `max_epochs`.

Grid: `configs/judge/grids/data_mix.yaml` (run names `hnXXX_loYYY` = extras in % of base). `dataset_stats.json` (MLflow) records realised counts.
