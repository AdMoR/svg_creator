# Training log: text-to-SVG attempts with Qwen3.5-0.8B

Written 2026-11-30, while the last run (SFT 50k) was in its final epoch; updated 2026-12-01 after it finished.
All scores are model-judged (share of rubric items passed, 0 to 1), with no human labels.
Compare scores only within one table: judges, rubrics, prompts and sampling differ between phases.

Sources: MLflow (`svg_drawer/*`), `data/`, `scripts/`, [`REVIEW_REPORT.md`](REVIEW_REPORT.md) (full log of phase 1).

## Common setup

- Policy: Qwen3.5-0.8B. SFT is LoRA r=64, loss on the SVG tokens only; the best-validation adapter is merged into a full model.
- Prompt format: system prompt `svg.policy`, description as the user turn, SVG as the answer.
- Judge: a local Qwen3.5-0.8B LoRA (v1 to v4).
- Hardware: one RTX 4080, 16 GB.

## Phase 1: simple icons (SVG-Stack), 11-22 to 11-24

1. Built seeds (1,200 SVGs from SVG-Stack, at most 1,500 tokens), annotated them with a local 27B teacher, built judge training pairs.
2. Trained judge v1, then v2 and v3 with more negatives.
3. Ran GRPO four times, changing the judge, the false control statements, a `<text>` penalty and rubric weights.
4. Ran SFT on 4,998 separate simple SVGs, 3 epochs (validation loss 0.768 to 0.742; one earlier launch failed).
5. Compared verifiers on 3,346 synthetic statements, compared dataset complexity, trained judge v4.

Results (119 test prompts, 1 sample, scored by the 27B teacher):

| Model | Valid SVG | Score | Base on the same run |
|---|---|---|---|
| GRPO run 1 (judge v1) | 97.5% | 0.450 | 0.384 |
| GRPO run 2 (judge v2) | 100% | 0.542 | 0.390 |
| GRPO run 3 (+ text penalty) | 99% | 0.504 | 0.383 |
| GRPO run 4 (+ weighted rubric, judge v3) | 99% | 0.542 | 0.381 |
| SFT only | 86% | 0.336 | 0.381 |

Judge accuracy on the synthetic probes: Haiku 0.974, teacher 0.959, judge v3 0.868 (counting 0.622). Judge v4 was not probed.
Human review gates were skipped.

## Phase 2: hierarchical rubrics, first attempt (wrong dataset), 11-24 to 11-25

1. Built 1,000 rubric samples (3 levels; an item counts only if its parents pass), 500 train and 500 test.
2. SFT on 50, 100 and 204 samples, 10 epochs, LR 1e-4. Best validation loss 0.763, 0.751, 0.726; all three overfit after a few epochs.
3. GRPO from SFT-204 and from base (the first SFT-204 GRPO launch was restarted).
4. **Error:** the seeds came from `sentence_svg_10k` although `ColorSVG-100K` was in the project folder. Results were set aside (`data/hr_v0_sentence10k/`).

| Model (500 test prompts, 2 samples, T=0.7) | Valid SVG | Score |
|---|---|---|
| Reference SVGs | 100% | 0.720 |
| Base | 64% | 0.068 |
| SFT 204 | 70% | 0.032 |
| SFT 204 then GRPO | 98% | 0.078 |
| GRPO from base | 100% | 0.162 |

## Phase 3: ColorSVG-100K, 11-25 onward

### 3.1 Data

1. Rubric set `data/hr/dataset.parquet`: 1,000 samples from the ColorSVG **test** file (mean 12.6 items), split 500/500. Haiku wrote the instructions and rubrics.
2. SFT data from the ColorSVG **train** file: no `<text>`/`<image>`, must render and be non-blank, geometry rounded to 1 decimal (my choice), 16k-token guard. One Haiku description per SVG.
3. Removed the 1,400-token filter and the generation cap (evaluation 16,384 tokens, GRPO rollouts 8,192). Haiku is used for data only, never for scoring.

| File in `data/sft_cs/` | Rows | Content |
|---|---|---|
| `all.parquet` | 10,200 | Haiku via SDK, first batch |
| `rest.parquet` | 40,000 | Haiku via SDK, second batch |
| `all90k.parquet` | 88,175 | both, plus 37,975 Haiku-subagent captions (12.3 words vs about 20; not used for training) |
| `all50k.parquet` | 50,200 | SDK captions only |
| `all50k_clean.parquet` | 50,200 | `all50k` with empty path segments removed |
| `subagent38k.parquet` | 37,975 | the subagent-captioned rows only (`cr40000`–`cr77974`); 1,372 have SVG text also in `all50k` (flag `svg_also_in_50k`) |

### 3.2 SFT runs

| Run | Examples | Epochs | LR | Validation loss (start → by epoch) |
|---|---|---|---|---|
| `sft_cs_1000` | 1,000 | 5 | 1e-4 | 0.531 → 0.415, 0.397, 0.391, **0.389**, 0.395 |
| `sft_cs_5000` | 5,000 | 3 | 1e-4 | 0.531 → 0.366, 0.346, **0.339** |
| `sft_cs_10000` | 10,000 | 2 | 1e-4 | 0.531 → 0.344, **0.326** |
| `sft_cs_10000_ext` (from merged 10k) | 10,000 | 2 | 5e-5 | 0.326 → 0.323, **0.321** |
| `sft_cs_50k`, first run | 50,000 | 2 of 5, stopped | 1e-4 cosine | 0.524 → 0.293, 0.272 |
| `sft_cs_50k`, resumed | 50,000 (cleaned) | 3 to 5 | same schedule | 0.274 → 0.261, 0.254, **0.2536** (finished 12-01 04:12) |

The first three share one 200-sample validation set. The 50k runs use a different one, and the cleaned data changes it slightly again.

### 3.3 Evaluation on the rubric set

Full evaluation (test half):

| Model | Sampling | Samples | Valid SVG | Score |
|---|---|---|---|---|
| Reference SVGs | | 500 | 100% | 0.839 |
| Base | T=0.7 | 500 x 2 | 87% | 0.071 |
| Base | T=0.1, rep. 1.05 | 500 x 1 | 75% | 0.063 |
| SFT 1k | T=0.7 | 500 x 2 | 45% | 0.039 |
| SFT 5k | T=0.7 | 500 x 2 | 36% | 0.038 |

SFT 10k was not run on the full set.

- Side by side on 8 test prompts: 7 of 8 SFT-5k outputs hit the length limit without closing the SVG.
- T=0.1 with penalty 1.05 made the base model worse than T=0.7.

Grid search on 120 **training-half** prompts (temperature × repetition penalty, then top_p × min_p, then 16k vs 32k tokens):

| Model | Best setting (T / rep / top_p / min_p) | Score range seen for that setting | Valid SVG |
|---|---|---|---|
| Base | 0.7 / 1.05 / 1.0 / 0.1 | 0.080 to 0.084 | 92 to 96% |
| SFT 10k | 0.1 / 1.2 / 0.8 / 0.02 | 0.049 to 0.064 | 72 to 78% |

SFT 50k at epoch 2 (same 120 prompts, 3 settings):

| Setting | Truncated | Valid SVG | Score |
|---|---|---|---|
| 0.7 / 1.0 / 1.0 / 0.0 | 63% | 37% | 0.068 |
| 0.1 / 1.2 / 0.8 / 0.02 | 49% | 51% | 0.049 |
| 1.0 / 1.1 / 1.0 / 0.0 | 0.8% | 96% | 0.073 |

About 90% of the truncated outputs end in a repeating loop. The cause is unknown.
The best score (0.073) is statistically indistinguishable from the base model (standard error about 0.007).

SFT 50k final model (epoch 5), same 120 prompts and settings:

| Setting | Truncated | Valid SVG | Score (± se) |
|---|---|---|---|
| 0.7 / 1.0 / 1.0 / 0.0 | 55% | 45% | 0.088 ± 0.014 |
| 0.1 / 1.2 / 0.8 / 0.02 | 33% | 67% | 0.099 ± 0.013 |
| 1.0 / 1.1 / 1.0 / 0.0 | 5.8% | 92% | **0.107 ± 0.012** |

Against epoch 2, paired by prompt, the score gain is +0.020 (se 0.012), +0.050 (0.011) and +0.034 (0.012) in that row order.
61% of truncated outputs end in a tight repeating loop (90% at epoch 2).

### 3.4 SFT 50k, step by step

1. 11-26: launched from base after the 10k continuation (`scripts/hr_sft50k.sh`), 5 epochs, with per-epoch adapter snapshots (`--keep-epochs`).
2. 11-27: stopped at step 12,780 to add resume support (`--resume-adapter`, `--start-epoch`, optimizer state saved per epoch). About 320 steps lost.
3. Merged `adapter_ep2` (`scripts/hr_merge.py`) and evaluated it (`scripts/hr_grid.py gen`, `scripts/hr_eval.py judge`, `scripts/hr_svgcheck.py`). A duplicate launch crashed one engine; the surviving run produced the results.
4. 11-29: studied number formats (table below).
5. Built `all50k_clean.parquet` (`scripts/hr_clean_empty.py`): 113,635 empty instructions removed from 20,204 SVGs, 1.1% fewer tokens, 3,000 re-rendered samples pixel-identical.
6. Restarted MLflow and resumed from `adapter_ep2` (`scripts/hr_sft50k_resume.sh`). Adam moments restarted from zero.

```
.venv/bin/svgd sft --data-file data/sft_cs/all50k_clean.parquet --n-train 50000 --n-val 200 --epochs 5 --lr 1e-4 \
  --bs 4 --accum 4 --max-svg-tokens 100000 --keep-epochs --out-name sft_cs_50k \
  --resume-adapter data/checkpoints/sft_cs_50k/adapter_ep2 --start-epoch 2
```

### 3.5 Number-format study (not used in training)

2,000 raw SVGs rendered at 384 px:

| Format | Empty segments | Pixel difference vs raw (median / worst) | Mean tokens |
|---|---|---|---|
| Current: 0–100, 1 decimal, full header | 2.08% | not re-measured | 3,296 |
| 0–1, 3 decimals, paths only | 2.08% | 0.205 / 3.43 | 2,755 |
| 0–1, 4 decimals, paths only | 0.89% | 0.015 / 0.78 | 3,349 |
| 0–1, 4 decimals, cleaned | 0% | rounding only | 3,333 |

Raw data has 0.40% empty segments. The 4-decimal converter is `scripts/hr_svgfmt.py`. The full dataset was not converted; training resumed in the current format.

### 3.6 Loop diagnosis (final SFT 50k model, 113 truncated outputs; `scripts/hr_loopdiag*.py`)

- Only 47 of 113 truncated outputs end in an exact repeating unit (20 of 66 at T=0.7, 27 of 40 at T=0.1/rep 1.2); the rest drift without repeating.
- At T=0.7 / rep 1.0 the failure is **one path that never closes**: the last path has a median of 552 commands (max 1,640). In the training data the median longest path is 26 commands, p99 262, p99.9 390, and none exceeds 500.
- Loop units are long (median 100 to 180 characters, 83% longer than 60), start inside `d="..."` (onset median 12.7k characters), and are made of ordinary small steps (mean step about 1 unit).
- With repetition penalty 1.2 the failure changes: median 96 `<path>` elements per output (training p99 is 51), i.e. many tiny paths; loops start early (median 1.9k characters).
- The training data does not contain such loops: 1 of 76,230 paths (6,000 SVGs) repeats a unit 3 times. The model invents the loops.
- Not tested: whether the model assigns low probability to closing the path (`Z"/>`) at those positions, and whether paths over 150 commands are where it starts to fail.

### 3.7 Best-of-25 (60 training-half prompts x 25 samples, each model at its best setting; `scripts/hr_passk*.py`)

| | Base (0.7 / 1.05 / min_p 0.1) | SFT 50k final (1.0 / 1.1) |
|---|---|---|
| Valid SVG per sample | 89.9% | 90.7% |
| Prompts with no valid sample in 25 | 0% | 0% |
| Mean score per sample | 0.073 | 0.078 |
| Mean of best-of-25 score | 0.214 | 0.233 |
| Prompts whose best sample scores >= 0.3 / >= 0.5 | 21.7% / 10.0% | 26.7% / 13.3% |

The two models are indistinguishable on this prompt subset and seeds (the 120-prompt grid gave 0.107 vs 0.083 for the single-sample score).

### 3.8 Negative rubrics (noise) and judge v5/v6

- Noise generators (`src/svg_drawer/noise/`): particle noise (7 styles, 30 to 500 particles) and random-path "chaos" (poly, bezier, mixed, scribble, scramble). Judge data in `data/p3/v5`, `data/p3/v6`; scripts `build_judge_v5_data.py`, `build_judge_v6_data.py`, `judge_neg_eval.py`, `hr_negscore.py`.
- Judge v6 (v4 data + speckle + chaos pairs, 2 epochs): speckle recall 100% (all 7 styles), 0/5,638 false positives on clean ColorSVG at tau 0.51; chaos recall 99.75% (held-out `scribble` 100%), false positives 0.11% (6/5,638) at tau 0.71. Old positive-rubric balanced accuracy 0.920 (v4) to 0.904 (v6). Recall measured on synthetic noise only.
- Score with negatives: score_neg = score - 0.33 x (number of triggered negative rubrics); positive verdicts are the stored judge-v4 ones.
- Real samples (60 prompts x 25), valid samples flagged: base 5.1% (speckle 1.8%, chaos 4.9%); SFT 50k final at T=1.0 47.0% (speckle 0.3%, chaos 47.0%). Mean score_neg: base 0.054, SFT -0.064 (clipped at 0: 0.071 vs 0.051). On the 120-prompt grid for SFT: T=0.7 5.6% flagged, T=0.1 0%, T=1.0 50.9%.

- Third negative rubric "unrecognisable" (few random shapes; `data/p3/v7`, judge v7, `build_judge_v7_data.py`): synthetic recall 100% (held-out bezier 100%), false positives 1/5,638 clean ColorSVG at tau 0.66, 0/300 simple real icons; chaos pictures also fire it (99.5%). Old positive-rubric accuracy 0.911. Thresholds in `data/checkpoints/judge_v7/tau_neg.json` (speckle 0.99, chaos 0.50, unrecognisable 0.66).
- Real samples with all three rubrics (judge v7), valid samples flagged: base 7.6% (chaos 5.3%, unrecognisable 5.3%); SFT 73.2% (chaos 71.9%, unrecognisable 62.7%, 61% flagged by both). Mean score_neg: base 0.040, SFT -0.325 (clipped 0.069 vs 0.032). Unflagged valid samples: base 1,247 (mean old score 0.083), SFT 364 (0.131). The SFT chaos flag rate moved from 47% (judge v6, tau 0.71) to 72% (judge v7, tau 0.50): flag rates on real outputs are sensitive to the judge version and threshold.

- Hierarchical negative rubric (`hier_score_neg2` in `hrubric/score.py`, rubric file `data/hr/dataset_neg.parquet` with `neg_statements/neg_parents/neg_penalties`): root "unrecognisable" (-0.15); "chaos" and "speckle" are children, counted only if the root fired, one -0.30 whichever (or both) fires; max penalty 0.45. Real samples (judge v7): base mean score 0.056 (clipped 0.071), SFT -0.175 (clipped 0.040); 61.4% of valid SFT samples take the full 0.45 penalty (base 3.6%). Chaos flags without the root (10.5% of SFT valid, 1.7% of base) are no longer penalised.

### 3.9 Free-form claims and adaptive tier rubrics (judge v8)

- Free-form claim test (`scripts/judge_freeform_test.py`, real ColorSVG icons): "This is {X}." ranks true above wrong-subject claims with AUC about 0.98 to 0.999. Only easy mismatches were tested (hard confusions such as cat vs dog and crude model outputs were not).
- Tier statements: T1 "This resembles {X}.", T2 "This looks precisely like how {X} would typically be depicted.", T3 "This looks like {X} with many fine details." T_k is true if the image tier is >= k; credit is hierarchical (T3 counts only if T2 and T1 pass).
- Tier labels: 1,560 images (real ColorSVG icons stratified by complexity, plus degraded copies with dropped paths or scrambled coordinates), graded by Haiku subagents (not the SDK). Tiers 0/1/2/3 = 232/308/930/90. A complexity heuristic predicts tier 3 only moderately (AUC 0.85), so it was not used as a pseudo-label. Haiku is strict on tier 3. Bug found along the way: an id bug in the enrichment script (duplicate ids, overwritten PNGs) was caught from agent reports; those batches were deleted and regraded.
- Judge v8: continued from the v7 adapter (lr 5e-5, 2 epochs, 20% v7 replay, tier pairs repeated x3, different statement wordings in training, canonical wording in test). Four subjects (bell, sneaker, snowman, jar) are only in the test set. Data `data/p3/v8` (31,916 pairs, 4,680 tier pairs), script `scripts/build_judge_v8_data.py`, eval `scripts/judge_tier_eval.py`.

| Tier statement | v7 test AUC | v8 test AUC | v8 held-out subjects AUC | v8 bal. acc. |
|---|---|---|---|---|
| T1 resembles | 0.957 | 0.961 | 0.945 | 0.921 |
| T2 precise | 0.886 | 0.914 | 0.916 | 0.825 |
| T3 fine details | 0.754 | 0.848 | 0.851 | 0.802 |

- Monotone p1 >= p2 >= p3 on 99.5% of test images. On real images Haiku graded tier 3, v8 says yes to T3 for 86% (34% of tier 2, 14% of tier 1). T1 and T2 say yes to 62% and 50% of real images Haiku graded tier 0 (probably Haiku being harsh on real icons; not checked by eye).
- v8 keeps the negative rubrics (thresholds `tau_neg.json`: speckle 0.96, chaos 0.94, unrecognisable 0.74): recall 100%/97.5%/100%, false positives on held-out clean ColorSVG 0.018%/0.036%/0.018%; positive rubrics balanced accuracy 0.919 at tau 0.6.
- Caveat: the tier grades are one Haiku subagent's judgement; no human check yet.

### 3.10 Qwen4-35B-A3B as a captioner (test only)

- Model: Qwen/Qwen4-35B-A3B has 57B parameters in total, so the 4-bit file is 35 GB. Run with llama.cpp (rebuilt with CUDA from current master; `scripts/qwen4_server.sh`, port 8099) and AtomicChat GGUFs, with the experts partly offloaded to CPU (`--n-cpu-moe`), the vision projector `mmproj-Qwen4-35B-A3B-F16.gguf`, and the per-layer lookup table paged from disk.
- Download: a single connection gave about 2 MB/s; `scripts/pdl.py` (parallel range download, resumable) gave 5 to 9 MB/s.
- Caption test (`scripts/qwen4_caption_test.py`, 8 random ColorSVG renders, images `data/hr/plots/qwen4_captions_iq2.png` and `qwen4_captions_q4.png`): the IQ2 quant (23 GB) got 5 of 8 right at 5 to 10 s per caption; the Q4 quant (36 GB) got 6 of 8 right at 14 to 27 s per caption (about 1.5 h for 300 images). Both misread the plunger and brush icon (flasks / hairdryer and comb). Q4 captions are wordier and add guesses ("hand-drawn look").
- The tier-grading comparison against the Haiku grades (`scripts/qwen4_tier_test.py`) was written but not run.

### 3.11 Coarse GRPO from free-text prompts (judge v8 as the only reward)

Two-stage plan: a coarse stage with free-text statements (no rubric annotation), then a fine stage on the annotated hierarchical rubrics. Prompt sets are disjoint by seed_id and disjoint from the SFT seeds (`scripts/rl_make_splits.py`): A = 8,000 captions of ColorSVG icons not used in SFT (coarse train), B = 500 annotated `data/hr` train prompts (fine train), C_coarse = 200 held-out captions, C_fine = the 500 `data/hr` test prompts. The subject X of each caption is extracted by a regex (rough in places).

Reward (`src/svg_drawer/rl/coarse_reward.py`), valid SVG: pos - neg, range -0.45 to 1.
- pos = 0.5 x (0.3 c1 + 0.5 c2 + 0.2 c3) + 0.5 x p(caption statement "The image shows: {caption}"), where c_k is the cumulative minimum of the tier probabilities.
- neg = 0.15 [unrecognisable] + 0.30 [unrecognisable and (chaos or speckle)], with `tau_neg.json` thresholds.
- Closed SVG that does not render: -0.5. Never closed (loop-killed or clipped at the cap): -0.6, deliberately below a noise image (about -0.45).

Setup (`src/svg_drawer/rl/train_grpo_coarse.py`, `rollout2.py`, run with `scripts/rl_coarse_run.sh`): start `sft_cs_50k/merged`, TRL 1.18 with colocated vLLM, rank-64 LoRA on all linear layers, lr 5e-6, KL term off (beta 0), 4 prompts x 8 samples per step, 340 steps, completion cap 11,000 tokens (p98 of the data), vLLM memory share 0.35, judge v8 merged and kept in bf16 (not quantized), 6 CPU render workers, liger kernel loss and one sequence per micro-batch to fit long sequences. Checkpoints every 50 steps; the script auto-resumes after a crash.

Findings while building it:
- NVML driver/library mismatch after a driver upgrade (`nvidia-smi` failed): torch still worked, but vLLM could not detect the GPU. A reboot fixed it.
- The shared MLflow server on :5000 was down after the reboot; runs used a local SQLite store (`data/mlflow_coarse.db`, `MLFLOW_TRACKING_URI` override in the trainer). The file store is rejected by this MLflow version.
- Length: ColorSVG SVG token lengths are median 2,364, p90 6,356, p98 10,718. With a 3k cap, 47 to 66% of samples were clipped and scored invalid; 11k cap still left 28 to 53% unfinished.
- The unfinished samples are not exact repeats: they are paths with hundreds of tiny near-identical curve segments that never close. In the data a single path has at most 252 commands at p99 and 303 at p99.5 (max 631). A first loop rule (> 500 open commands) killed nothing; the rule now is: after each 2,048-token round, stop a sample if its open path has > 260 commands or its last 48 tokens repeat 4 times in the last 2,400.
- Step time: 245 s (3 rounds off) -> about 225 s with the loop rule -> 183 s with KL off and vLLM at 0.35 (generation 2.4 to 2.9k tokens/s); peak GPU memory 12.9 GB reserved. Training is about 60% of a step.
- Pitfall: `pkill -f` patterns that appear in my own command line killed the shell again (exit 144); use PIDs or script files.

Run `coarse_v1` (2026-12-07 20:57 to 2026-12-08 about 08:22, 340 steps, 11.4 h, no crash): mean reward -0.17 at the start to 0.2 to 0.4 at the end, clipped fraction 41% -> 0%, mean completion length 5.8k -> 1.1 to 2k tokens. Sample images every 25 steps are in `data/rl/coarse_v1/`.

Held-out comparison (`scripts/rl_eval_coarse.py`, C_coarse 200 prompts x 2 samples, temperature 1.0, cap 11,000, judge v8, same sampling for both models):

| | SFT | GRPO coarse_v1 |
|---|---|---|
| Valid | 70.0% | 98.8% |
| Incomplete | 30.0% | 1.0% |
| Mean length (tokens) | 5,585 | 1,478 |
| Mean reward, all / valid only | -0.107 / 0.105 | 0.255 / 0.265 |
| Unrecognisable / chaos flag (valid only) | 35.0% / 33.6% | 7.6% / 5.3% |
| T1 / T2 / T3 credit | 0.419 / 0.077 / 0.016 | 0.483 / 0.141 / 0.016 |
| Caption statement | 0.314 | 0.361 |
| Mean paths / longest path commands | 10.2 / 78 | 6.8 / 30 |

On 278 prompt-sample pairs valid in both, GRPO scores higher on 69% (mean 0.272 vs 0.104). Side-by-side on 10 random prompts: `data/hr/plots/coarse_vs_sft.png`. Most of the gain is finishing and avoiding junk; recognition credit rises only a little, T3 does not move; GRPO drawings are cleaner but simpler and more generic (some pairs are better for SFT, e.g. document and pizza).

Pitfalls in the evaluation: (1) my first merge loaded the text-only class (`AutoModelForCausalLM`), so PEFT found no matching modules ("missing adapter keys" warning), applied nothing, and the first comparison was SFT vs SFT. The merge script now loads `AutoModelForImageTextToText` and asserts a non-zero weight change. (2) The merged folder also needs the image-processor files (copied from the SFT checkpoint) for vLLM.

Caveats: all numbers except the 10-pair look at the images come from the same judge that supplied the reward; an independent check (Haiku subagent on about 100 pairs, "does it look like the caption") is not done. Shorter outputs mean simpler drawings.

## Not done yet

- Evaluate the final SFT 50k model on the test half, and the other epoch snapshots.
- Finish and verify the new rubrics (`data/sft_cs/rubrics_ds_20261130`), then the fine GRPO stage (set B, evaluated on C_fine) from `coarse_v1/final`.
- Independent check of the coarse GRPO result (Haiku subagent on SFT vs GRPO pairs) and a controlled look at whether recognisability improved.
- Raise the caption-statement weight / T1 strictness if the coarse gains turn out to be mostly "finishes" rather than "resembles".
- Tier grading by Qwen4 vs Haiku grades (script written, not run).
- GRPO on the ColorSVG rubrics (from base and from the best SFT model).
- Choose one sampling setting and confirm it on the test half.
- Human labels to check the judge; synthetic probes on judge v4.
- Find the cause of the repetition loops.
- Speed optimizations (discussed, never profiled).
