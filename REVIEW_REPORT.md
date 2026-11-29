# Implementation report: items for reviewer attention

Nothing is committed (plan ground rule: commit only on request). Untracked: `pyproject.toml`, `uv.lock`, `src/`, `tests/`, `scripts/`, `configs/`, `README.md`, this file; `.gitignore` modified.

## Status per phase

| Phase | State |
|---|---|
| P0 setup | Done: uv env (py3.12), MLflow init (experiments, 7 prompts, 9 label schemas), models downloaded, teacher served, smoke test traced. **Not done:** vLLM install/check, UI check that the image shows in the trace span. |
| P1 seeds | Done, run `v1`: 1200 seeds (960/120/120 train/val/test). Contact sheet at `data/p1/v1/contact_sheet.html`, logged to MLflow. **G1 awaits human.** |
| P2 pilot | Run `pilot_nothink`: 49/50 seeds kept, avg 7.7 verified rubric items, 1.8 items/seed dropped by verify (`data/p2/pilot_nothink/annotations.parquet`). One sample looked sensible but its description was cut off mid-sentence ("...or other"): check for truncation at `max_tokens=3000`/description length in G2. Thinking-on A/B and full run **not run**. **G2 awaits human.** |
| P1b, P3, P4, P5, P6 | Code written, **never executed** (need annotations, gates, vLLM). Treat as untested drafts. |

Stopped at gates: the plan requires human results at G1/G2 before scaling. `svgd review create G2 --batch pilot --n 50` creates the labeling session once the pilot traces exist.

## Measured numbers (plan §9 / ground rules say to record them)

- Teacher `UD-IQ4_XS` (14.35 GB) + `mmproj-F16`, 2 slots, ctx 16k total, KV q8_0: **fits fully on GPU, ~15.6 GB of 16.4 GB used**. Very little headroom: 4 slots or larger ctx will likely OOM; the 0.8B model can't be loaded alongside (expected, teacher is OFF in those phases).
- llama.cpp build supports the Qwen3.8 arch + mmproj; JSON-schema constrained output with image input worked (§9.1, 9.3 verified; `enable_thinking=false` was passed, effect not separately verified).
- Throughput: ~15-19 s per seed for annotate + verify (2 slots) → ~5 h for 1k seeds.
- Qwen3.5-0.8B loads in transformers 5.24 with image input; p(yes) from logits works (untuned: 0.998 for a true statement, 0.001 for a false one). yes ids `[7179, 9175, 9405, 9542]`, no ids `[874, 2083, 2233, 2665]`. Fast kernels (`flash-linear-attention`, `causal_conv1d`) are missing, so it runs on slow reference paths; this will hurt P4/P5 speed.

## Deviations and decisions to review

1. **Teacher file names**: the repo's IQ4_XS is `Qwen3.8-27B-UD-IQ4_XS.gguf` (unsloth "UD" quant), not a plain IQ4_XS.
2. **Dataset loading**: `datasets` streaming was flaky (connection resets, crash at interpreter exit), so seeds are read from downloaded parquet shards via `huggingface_hub` + pyarrow. Fixed-seed shuffling is by shard and within row groups only, not a global shuffle.
3. **SVG-Stack has no licence column** (only `Filename`, `Svg`). `Filename` is kept for attribution; licensing of the content needs a human decision before any release.
4. **Dependencies**: `vllm` is a separate extra and **not installed** (`uv sync` resolved a bogus `vllm==0.1.2` sdist; `uv pip install vllm` resolves 0.34.0 but may replace the installed torch 2.15). Needs a deliberate install. `torchvision` was added (the Qwen processor needs it). `sentence-transformers` (V4 hard negatives) is not a dependency; code falls back to hashed bag-of-words embeddings, which is much weaker.
5. **Number rounding** in normalization is applied only to geometry attributes (not the whole string, which would corrupt `#123456` colors and ids). `style` attribute numbers are not rounded.
6. **P1 filters**: the 98 % non-white cap (min RGB < 245) rejects any seed with a full-bleed pale background, which conflicts with the plan's own worked example (pale-blue sky). `<text>` seeds are dropped (v1 option). Of 1200 seeds many are glyph/CJK-character icons and a few look broken (see contact sheet): G1 should judge this. pHash dedup keeps one seed per cluster, so the cluster-grouped split is effectively a per-seed split; near-duplicates between *different* clusters at Hamming 5-8 may still leak across splits.
7. **Split size**: 1200 candidates give 960/120/120, versus the plan's ~800/100/100 for "1k". Annotation drops (<4 verified items) will reduce it.
8. **MLflow API limits (3.18, non-Databricks)**: label schemas cannot use `InputTextList`, `title`, or `overwrite`. `bad_items` is a free-text field (comma-separated ids). Schemas are experiment-scoped and live in `svg_drawer/reviews`, but `review create` attaches traces from the gate's own experiment; verify the labeling UI shows the schemas for those traces. `review pull` assumes human assessments appear as `source_type == "HUMAN"` on trace assessments; untested.
9. **Prompts** are registered in the MLflow registry, but the code reads the local `prompts/*.md` files and records `"local"` as prompt version instead of `name@version`. A12's traceability is therefore incomplete.
10. **V1-V6 mix** in P3 is emergent from per-seed generation, not enforced to the 30/10/15/15/10/10/10 target; no label-balance step beyond `judge.dataset.balance` on the training split. Expect true-heavy data.
11. **P3/P4/P5/P6 are untested** against real models. Specific risks: TRL 1.18 `GRPOTrainer` argument names (`vllm_mode`, `vllm_gpu_memory_utilization`, reward kwargs from dataset columns) were written from memory; Qwen3.5 as a text-only policy under TRL/vLLM is unverified (§9.6); the judge shares the GPU with policy+vLLM and the memory plan (~12.5 GB) is unchecked; judge training uses full-vocab cross-entropy on the last position with left padding; `Judge.build_inputs` passes `enable_thinking=False` to the chat template, unverified for the processor.
12. **Reward**: matches §6.6, plus `extract_svg` also accepts self-closing `<svg/>` and strips `<think>` blocks. Note a blank SVG gets R0=true and can still score high if the judge is lenient (the test uses a stub judge to show this), which is precisely the hacking risk the plan lists.
13. **Tests**: 9 CPU tests pass (normalize, filters, render, extract_svg, reward, mutations, schema, clustering). No tests for annotate/judge/GRPO code.
14. The Next.js GitHub Pages site (`app/`, `components/`, `lib/`) is untouched.

## Next steps for a human
1. Review `data/p1/v1/contact_sheet.html` (G1; ≥ 90 % keepable).
2. Inspect the P2 pilot, run `svgd review create G2 --batch pilot --n 50`, label in the MLflow UI, then `svgd review pull G2 --batch pilot`.
3. Decide on the thinking-on A/B, vLLM installation, and licence handling.
4. Teacher was stopped after the pilot (`scripts/serve_teacher.sh` restarts it).

---
## Update after reviewer answers (12-sample early test)

Decisions applied: plain `load_dataset` (non-streaming, global shuffle); **no number rounding** (seeds rebuilt as `v2`, the earlier `v1` and `pilot_nothink` run are obsolete); licensing not a concern; `<think>` stripping kept; upper non-white cap removed (`max_nonwhite: 1.0`, blank/flat images are still rejected by the pixel-std check, so full-bleed pale backgrounds are kept); P3 now subsamples to the target variation mix per split (`pairs_balanced.parquet`, used by judge training; types with no rows, e.g. V6 before P1b, are dropped and the mix renormalised).

Dependencies: added `sentence-transformers`, `tabulate`, `flash-linear-attention`, and `vllm==0.34.0` (extra `vllm`). vLLM forces `torch==2.14` / `transformers 5.22.2`; pinned in `pyproject.toml` (`uv sync --extra dev --extra gpu --extra vllm`). `causal-conv1d` is **not** installed (no `nvcc`); the transformers reference path is used.

12-seed run (`t12`, P1 `v2`), all on the real models:
- P2: 12 seeds annotated (teacher). P3: 275 pairs (V0 95, V1 36, V2 35, V3 23, V4 16, V5 70 of which 59 true); ~23 pairs/seed → ~22k for 960 seeds, as planned. Pairs read plausibly; V5 mirror/translate mostly stay true (as expected). Quality still needs the G3 human check.
- P1b (vLLM): works; base R0 rate 0.80 (20 samples), mean 612 tokens, 1536-token cap hit at least once.
- P4 (judge LoRA): trains, saves adapter + τ. The 38-pair val set is too small to mean anything (untuned baseline scored 1.0). Real numbers need the full set.
- P5 (GRPO, 2 steps, group 4): runs end to end with vLLM colocate, in-process judge and the rubric reward (mean reward 0.45). Fixed on the way: `vllm_max_model_length=4096`. Rollout tracing/feedback verified in isolation (fixed an async-flush bug); not yet exercised inside a long run. Memory headroom for the full-size config (group 8 × 8 prompts) is untested.
- P6 audit code (`eval/audit.py`, `eval/report.py`) still untested.
- Teacher is stopped; GPU free.

### Autonomous run (reviewer asked to proceed without waiting for gates; G1/G2/G3 were therefore SKIPPED and still need a human)

- **P2 full** (`data/p2/full`, 1,194/1,200 seeds; 955 train / 120 val / 119 test): descriptions 41-152 words (earlier truncation not reproduced), 8.1 verified items/seed, 15.8 % of rubric items dropped by verify (highest for shape 22 %, count 21 %, relation 20 %), code-vocabulary leak 0.3 %. **Weak spots:** the `style` tag is 91 % `flat_illustration` (useless for slicing: use `difficulty_bucket`/deterministic features instead); 18 % of `short_prompt`s exceed 15 words (affects only V1 positives).
- **P1b** (`data/p1b/full`): base-model R0 rate **0.792**, 8.5 % of samples hit the 1,536-token cap, mean 549 tokens. This is the baseline for the policy's R0 target (>= 0.95).
- **P3** (`data/p3/full`, ~3.3 h): 34,092 pairs (V0 9,685 true; V1 3,406 true; V2 3,466 false; V3 2,181 false; V4 1,401 false; V5 6,697 of which 80 % true; V6 7,256 of which 70 % false). Unbalanced raw file `pairs.parquet`; target-mix file `pairs_balanced.parquet` is what training reads. G3 (human label check, esp. V2 "addition already present") still needed.

Still open: G1/G2/G3 human reviews; thinking-on A/B; full P2 (~5 h teacher time); the P2 description truncation seen in the pilot should be checked on `v2` output.

---
## Autonomous pipeline results (P4-P6). Gates G1/G2/G3/G4/G5 were skipped (no human labels); every number below is vs teacher labels, not human labels.

| Stage | Result |
|---|---|
| P4 judge v1 (`data/checkpoints/judge_v1`, tau 0.38) | val balanced acc 0.921 (untuned baseline 0.66), FPR on controls 0.099 (borderline vs <= 0.10). Val has no on-policy pairs. |
| P5 run 1 (judge v1, no controls, 120 steps) | reward 0.41 -> 0.585; completions shorter (472 -> 303 tokens). |
| P6 audit run 1 (119 test seeds, 1 sample, T 0.7) | R0 0.975; teacher score base 0.384 -> 0.450 (**+0.066**, se 0.022, below +0.15 target); judge-teacher gap 0.099 and growing with score (0.24 when judge > 0.8): judge over-credited its favourites. |
| Follow-up job | policy run-1 samples on train seeds (R0 0.981 vs 0.792 base), teacher-labelled (15,166 pairs, only 43 % true) -> judge v2 data (`data/p3/v2`, on-policy share raised to 30 %). |
| P4 judge v2 (`data/checkpoints/judge_v2`, tau 0.63) | val balanced acc 0.927, **FPR on controls 0.053**. |
| P5 run 2 (judge v2 + 2 control items/prompt (A7), 240 steps, `data/checkpoints/grpo-20261123-154706/checkpoint-240`) | reward 0.49 -> 0.67 (includes controls, not comparable to run 1); no zero-advantage collapse. |
| **P6 audit run 2** | **R0 1.00** (target >= 0.95); teacher score base 0.390 -> policy 0.542, paired **+0.152** (se 0.022; win 62 %, loss 15 %) (target +0.15: met only at the boundary); judge-teacher gap **0.079** (target <= 0.10); judge/teacher corr 0.66. Gap is still 0.21 for the 20 outputs the judge scores > 0.8 (small n). |

Caveats for the reviewer:
- Targets are met on 119 test seeds x 1 sample: the +0.15 margin is within one standard error, so treat it as "about at target". No pass@k, no CLIP/DINO diagnostic, no multi-checkpoint selection was done (only checkpoint-120 of run 1 and checkpoint-240 of run 2 were audited).
- Teacher is the only ground truth: judge training data, labels and the audit all come from the same 27B model, so shared teacher errors (counts, relations) are invisible. Human G2/G3/G4/G5 reviews are the real validation and are still outstanding.
- Policy outputs are on average shorter than base (647 vs 894 chars): inspect rollouts for "simpler drawings that still pass rubric items" (hacking check G5 not done by a human). Rollout traces were only logged every 20th reward call.
- Models are not registered in the MLflow model registry (`svg_drawer_judge`, `svg_drawer_policy`) and the `judge_gold_v1`/`seeds_gold_v1` datasets were not created (need human labels). Adapters live under `data/checkpoints/` (git-ignored).
- Code changes made during the run: `p1b` accepts `--adapter`; GRPO `--controls` now really feeds control statements (V2/V3 teacher-verified absent) into the reward; `svgd label-policy`, `scripts/p6_stage.py`, `scripts/build_judge_v2_data.py` added.
- Teacher stopped; GPU free. Nothing committed.

## Runs 3 and 4 (text penalty, weighted rubric, judge v3 with V7/V8 negatives)

119 test seeds, 1 sample each, scores from the local 27B teacher (rubrics also by it). "Weighted" = identity 3 / structure 2 / appearance 1 / background 0.5.

| | Run 2 | Run 3 | Run 4 |
|---|---|---|---|
| Changes | judge v2, controls | + 0.3 `<text>` penalty | + weighted reward, judge v3 (V7/V8 negatives) |
| Valid SVG (R0) | 1.00 | 0.99 | 0.99 |
| Teacher score, policy (base) | 0.542 (0.390) | 0.504 (0.383) | 0.542 (0.381) |
| Paired gain, unweighted | +0.152 | +0.121 | +0.161 (se 0.023) |
| Paired gain, weighted | n/a | +0.112 | +0.145 (se 0.026) |
| Judge - teacher gap | 0.079 | 0.077 | 0.027 |
| `<text>` in outputs | 33% | 0% | 0% |
| `<path>` in outputs | 9% | 1% | 7% |

Run 4, item pass rate by group (base -> run 4): identity 0.17 -> 0.29, structure 0.15 -> 0.31, appearance 0.45 -> 0.71, background 0.79 -> 0.96. Drawings matching every item: 1 -> 3 of 119.
Caveats: single sample per seed; base re-sampled per run (base score varies 0.381-0.390); teacher also wrote the rubrics; `<path>` is still rare, so complex shapes are not attempted; visual review of 20 run-4 outputs: simple icons mostly right, complex seeds still wrong or blank.

## Verifier error analysis (judge v3, 27B teacher, Claude Haiku)

Three independent looks; files in `data/analysis/` (`judge_stats.md`, `probes/probe_report.md`, `teacher_vs_haiku.parquet`, `adjudication.parquet`).

**1. Synthetic probes with exact truth** (160 scenes of 2-5 coloured shapes on a 3x3 grid, 3,346 true/false statements built from the scene, no human or model labels):

| | Teacher (27B) | Haiku | Judge v3 |
|---|---|---|---|
| Accuracy | 0.959 | 0.974 | 0.868 |
| False-positive rate | 0.056 | 0.023 | 0.069 |
| False-negative rate | 0.025 | 0.029 | 0.195 |
| count | 0.942 | 0.955 | **0.622** |
| position | 0.934 | 0.920 | 0.828 |
| relation | 0.982 | 0.993 | 0.908 |
| color | 0.970 | 0.994 | 0.943 |
| background | **0.903** | 1.000 | 1.000 |
| object | 1.000 | 1.000 | 0.992 |

- The teacher is wrong mostly on backgrounds (says yes to a wrong background colour 19% of the time) and on counts and positions; it is a good but not perfect labeller (about 4% error).
- The judge under-credits correct counts (it says yes to only 48% of true count statements) and positions (77%): it is far worse than the teacher there, which is where our drawings fail.

**2. Judge v3 on its own validation/test pairs** (acc 0.93-0.94, train 0.96): easy on V2/V7/V8 (0.98-0.99), hard on V3 flips (0.865), V4 mismatch (0.863) and V5 mutations (0.876, FPR 0.32). By group: appearance 0.97, background 0.96, identity 0.93, structure 0.905; count 0.88 (FPR 0.15). Train-val gap is only 2 points, so this is not under-fitting: the remaining error is on genuinely hard negatives, and the label noise (~4-5% teacher error) caps the measurable accuracy near 0.95.

**3. Teacher vs Haiku on 3,728 (render, rubric item) pairs from runs 3 and 4:** they agree on 87.7% of items; Haiku says yes more often (44% vs 40%), mostly on identity/count items (object 26% vs 16%). I judged 24 disagreements by eye (12 per direction): when the teacher said no and Haiku yes, I sided with Haiku 5 times, with the teacher 3 times, 4 unclear; when the teacher said yes and Haiku no, I sided with the teacher 8 times, Haiku 2, 2 unclear. Both are wrong on roughly 4-5% of items; the teacher is slightly strict. Small sample, one reviewer.

## SFT stage, dataset complexity, and judge v4 (2026-11-24)

**SFT on a separate SVG set did not help.** SFT (LoRA r=64, 4,998 seeds disjoint from the GRPO seeds, Haiku descriptions, 3 epochs, val loss 0.768 → 0.742) was evaluated on the same 119 test seeds, 1 sample each, scored by the 27B teacher (`data/p6/sft`, `data/p6/run4`):

| Model | Valid SVG | Teacher | Weighted | Mean chars | `<text>` |
|---|---|---|---|---|---|
| Base Qwen3.5-0.8B | 91.6% | 0.381 | 0.275 | 988 | 11% |
| After SFT | 85.7% | 0.336 | 0.218 | 716 | 0% |
| GRPO run 4 | 99.2% | 0.542 | 0.419 | 539 | 0% |

SFT minus base is -0.045 (se 0.026, not significant; wins 34%, losses 46%); -0.026 on the 93 seeds valid in both. SFT hard seeds are valid only 75% of the time. Judge v3 and the teacher agree on the SFT outputs (gap 0.018), so this is not judge over-credit. Hypothesis, not tested: the SFT data are simple icons, so SFT shortens and cleans outputs without improving faithfulness. GRPO from the SFT model therefore starts below the base; no long GRPO run was started because the 12 h budget was exhausted (judge v4 and SFT eval finished ~09:00, then the session idled until 20:33).

**Judge v4** (adds V9 synthetic count/position/relation scenes) trained in ~27 min, tau 0.51. Its validation accuracy and probe results are not yet checked.

**Dataset complexity** (`scripts/complexity_compare.py`, `data/analysis/complexity/stats.parquet`; SVG-Stack all 12 shards, 2,169,710 SVGs):

| Median | SVG-Stack | instruct_svg (617) | sentence_svg_10k (11,170) |
|---|---|---|---|
| chars | 1,395 | 2,255 | 1,793 |
| shapes (p75 / p90) | 2 (7 / 17) | 4 (8 / 14) | 19 (29 / 42) |
| path commands | 32 | 63 | 132 |
| colours | 1 | 0 | 19 |

- SVG-Stack is mostly simple (median 2 shapes) but has a complex tail. My seeds are capped at 1,500 tokens (~3.5k chars), which keeps 76% of the raw data and drops the complex part (median 9-26 shapes, more gradients). Seeds have a median of 1-2 shapes; only 3% of GRPO seeds and 5% of test seeds have 10+ shapes. "Hard" is only relative within this narrow range, and the test set under-represents complex drawings.
- sentence_svg_10k is the complex source (about 10x the shapes of SVG-Stack, many colours, a sentence per SVG). instruct_svg is slightly richer than SVG-Stack but small.
- SVG-Stack contains `<text>` in 8.4% and `<image>` in 1.2%; the other two have none.
- Duplicates: no exact match (whitespace removed) between the three sources; 0.15% inside SVG-Stack. With geometry only (colours and style ignored), 77 of 617 instruct_svg SVGs (12%) are in SVG-Stack; sentence_svg_10k has none. Perceptual near-duplicates (pHash) were not checked.
- Proposal, not built: add sentence_svg_10k as a held-out complex test set, drop the 77 instruct_svg overlaps, and stratify difficulty by shape count. Example images: `data/examples_p75/` (p75 SVG-Stack), `data/examples_p75/instruct_svg/`, `data/examples_base/index.html` (8 untuned-Qwen generations with teacher scores).
