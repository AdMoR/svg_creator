# SVG Drawer

Text-to-SVG with a small model (Qwen3.5-0.8B), trained with SFT and GRPO against a learned judge.

## Explored options

Scores are the share of rubric items a drawing passes (0 to 1). All are **model-judged, with no human labels**. Compare numbers within a table only: judges, rubrics and test sets differ between tables.

### 1. GRPO on simple icons (SVG-Stack)

119 test prompts, 1 sample each, scored by a 27B teacher model.

| Option | What changed | Valid SVG | Score (base) |
|---|---|---|---|
| Run 1 | GRPO, judge v1 | 97.5% | 0.450 (0.384) |
| Run 2 | judge v2, false control statements in the reward | 100% | 0.542 (0.390) |
| Run 3 | + penalty on `<text>` | 99% | 0.504 (0.383) |
| Run 4 | + weighted rubric, judge v3 (more negatives) | 99% | **0.542** (0.381) |
| SFT only | 5k extra SVGs, no GRPO | 86% | 0.336 (0.381) |

- Run 4 is the preferred option: same score as run 2, no `<text>`, and the smallest judge-teacher gap (0.027 vs 0.079).
- SFT on simple icons did not help.
- Complex drawings still fail.

### 2. Which judge can we trust?

3,346 synthetic statements with exact ground truth.

| Verifier | Accuracy | Counting accuracy |
|---|---|---|
| Claude Haiku | 0.974 | 0.955 |
| 27B teacher | 0.959 | 0.942 |
| Small judge v3 | 0.868 | **0.622** |

The small judge is weak on counts and positions. Judge v4 adds synthetic examples for these; it was not re-probed.

### 3. Harder drawings with hierarchical rubrics

A detail only counts if its parent object is also drawn. 1,000 prompts, scored by judge v4.

**First attempt** (sentence_svg_10k, used by mistake), 500 test prompts, 2 samples:

| Model | Valid SVG | Score |
|---|---|---|
| Reference SVGs | 100% | 0.720 |
| Base | 64% | 0.068 |
| SFT (204 examples) | 70% | 0.032 |
| SFT then GRPO | 98% | 0.078 |
| GRPO from base | 100% | **0.162** |

**Second attempt** (ColorSVG-100K), reference SVGs score 0.839:

| Model | Sampling | Test samples | Valid SVG | Score |
|---|---|---|---|---|
| Base | T=0.7 | 500 x 2 | 87% | 0.071 |
| SFT 1k | T=0.7 | 500 x 2 | 45% | 0.039 |
| SFT 5k | T=0.7 | 500 x 2 | 36% | 0.038 |
| Base | T=0.1, rep. 1.05 | 500 x 1 | 75% | 0.063 |

SFT lowered both validity and score, mostly because outputs hit the length limit.

### 4. Sampling settings

Grid search on 120 training prompts (ColorSVG rubrics).

| Model | Best temperature / rep. penalty / top_p / min_p | Valid SVG | Score |
|---|---|---|---|
| Base | 0.7 / 1.05 / 1.0 / 0.1 | 92% | 0.080 |
| SFT 10k | 0.1 / 1.2 / 0.8 / 0.02 | 72% | 0.049 |
| SFT 50k (epoch 2, 3 settings only) | 1.0 / 1.1 / 1.0 / 0.0 | 96% | 0.073 |

- Too little repetition penalty at low temperature causes truncation; too much breaks the base model.
- Doubling the length limit (16k to 32k tokens) changed the score by less than 0.01.
- Re-running the same setting can move the score by about 0.015, and none of these settings is confirmed on test prompts.

### Next steps

1. Run GRPO on the ColorSVG rubrics (best v0 option, not yet evaluated there).
2. Get human labels to check the judge and teacher.
3. Check judge v4 on the synthetic probes.

Details: [`PLAN.md`](PLAN.md) (design), [`REVIEW_REPORT.md`](REVIEW_REPORT.md) (full log of the first experiments). Datasets, checkpoints and raw results are not in the repo.

## Quickstart

```bash
uv sync --python 3.12 --extra dev --extra gpu --extra vllm
.venv/bin/python -m pytest                        # CPU tests
svgd mlflow init                                  # experiments, prompt registry, label schemas
svgd seeds build --n-candidates 1200 --run-id v1  # seed SVGs (CPU)
scripts/generative_svg/serve_teacher.sh                          # teacher on :8081 (needs a free GPU)
python scripts/generative_svg/p0_smoke.py --p1-run v1            # smoke test + throughput
svgd annotate --run v1 --limit 50                 # annotation pilot
svgd review create G2 --batch pilot --n 50        # human review session
```

The Next.js app (`app/`, `components/`, `lib/`) is the GitHub Pages site.
