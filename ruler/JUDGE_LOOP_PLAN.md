# Judge <-> policy loop: plan (written 2026-12-27, not started)

Goal: a 0.8B readability judge (Qwen3.5-0.8B + LoRA, P(yes) on rubric item 1) that a GRPO policy cannot fool, measured by how well the judge agrees with
the 27B reference (Qwen3.8-27B) on drawings of the policy trained against it. Two base requirements must hold at every step.

## Metrics
| id | name | definition | role |
|---|---|---|---|
| M1 | description AUC | natural drawing scored under its own description vs under 3 other samples' descriptions; AUC of P(yes) | hard requirement |
| M2 | null ladder | ladder "positive edited to null" (level 0 = primitive form ... +P = finished natural drawing): share of level pairs in the right order (and share of ladders fully ordered) | hard requirement (pairwise constraints) |
| M2 ends | | P(null) and P(positive); preferred 0 and 1, acceptable 0.4 / 0.6: the pairwise order matters, the full range does not | loose, reported |
| M3 | policy agreement | Spearman (and Pearson) of p08 (judge) vs p27 (27B) on held-out-prompt drawings of the current policy generation | loop objective |

- Selection (early stopping, choosing runs) uses the **validation** set only; the **test** set is computed for every run and only reported.
- p27 is never a regression / distillation target. It is used (a) to compute M3 and (b) through accept / reject thresholds to label pairs
  (policy pairs, hard negatives), as today. (b) is to be confirmed, see caveats.
- Baseline in every table: the untrained 0.8B judge (same prompt, no adapter).

## Data
- **Base = edits-only set, ~62.7k samples** after the ladder rebuild (54.9k multi-shape ladders + 7.8k single-shape samples; 47.4k today):
  multi-shape = natural SVG vs its edits (build-up parts, noise, primitive; wrong-subject levels kept inside the ladder unless decided otherwise);
  single-shape = natural vs another single-shape drawing of a clearly different concept (`wrong_subject_single`).
- **Blank images removed**: 260 of 460,839 images are blank (192 primitives, 49 natural single-shape SVGs, 19 others); their ladder levels / pairs / samples are dropped.
- **Volume multiplier** on the base: start at 0.1x (~6.3k samples), promising settings move to 0.25x (~15.7k) then 1x.
- **Extra pair sets**, each as a share of the base volume, drawn from the training set: hard negatives (mining, 33k), policy pairs (9.4k),
  wrong_subject_matched, generated noise, hard_edit (needs the 27B), and the pairs mined in the loop (below).
- **Validation +100%**: the frozen 500 series stay; 500 more series come from the training set (same stratum mix), plus 600 single-shape samples.
- **Test = 50% of validation**: 500 series (the 78 legacy paper ladders + 422 from the training set) + 300 single-shape samples. The legacy 78
  are also reported alone, because older judges were trained on the other 422.

## Phase A: judge that meets M1 and M2 (generation 0)
| step | run | volume |
|---|---|---|
| A0 | untrained judge, evaluated only | - |
| A1 | base (edits only) | 0.1x |
| A2-A6 | A1 + one extra set each (hard negatives, policy pairs, wrong_subject_matched, generated noise, hard_edit) | 0.1x + 0.5x of base per extra set |
| A7 | A1 + every set that helped | 0.1x |
| A8 | best 2 + A1 | 0.25x |
An extra set is kept when it improves M3 on the generation-0 validation drawings without breaking M1 / M2. Thresholds (proposal, fixed after A0 / A1):
M1 >= .90 and M2 order >= .90 on validation, M2 ends P(null) <= .4 and P(positive) >= .6 on average.

## Phase B: loop, at least 5 policy generations
Prompts: GRPO training prompts (train split); mining prompts (another train subset); M3 selection prompts (gate "select" half, 60 prompts x 4) and
M3 report prompts (gate "report" half). Generation 0 = the current `coarse_v1` drawings (434 valid, p27 stored).
For g = 1, 2, ... (at least 5):
1. **Judge J(g-1)** meets M1 and M2 on validation (otherwise it is not used).
2. **GRPO**: policy pi(g) from pi(g-1), reward = J(g-1) P(yes) (0 for invalid / blank SVG) (`scripts/generative_svg/ruler_rl08.py train`).
3. **Generate**: pi(g) draws 4 per prompt on the M3 prompts (480) and on the mining prompts (~1,000 prompts -> 4,000 drawings).
4. **Score**: the 27B scores all new drawings (thresholded labels only); M3(g) = agreement of J(g-1) with the 27B on pi(g)'s M3-report drawings
   (how much the policy fooled the judge) and of every earlier judge on them (cross-generation table).
5. **Judge update J(g)**: new pairs from pi(g)'s mining drawings: accepted vs rejected drawings of one prompt (style-matched), drawings J(g-1)
   liked and the 27B rejects (hard negatives); added to the pool with the earlier generations' pairs (replay). Retrain at the Phase A setting;
   select on M3 of pi(g)'s M3-select drawings, subject to M1 / M2.
6. Report: M1, M2, M3 per generation, untrained and previous judges as baselines, examples of the policy's drawings with p08 / p27.

## Cost (estimates)
Judge training ~2.8 s per ladder series (big run): 0.1x ~5-7 h. GRPO per generation ~6-10 h (to measure). 27B: ~4,500 calls per generation, ~1 h at 1.3 calls/s.
One GPU (16 GB): 27B, judge training and GRPO run one after another. Phase A ~2 days, each generation ~15-20 h, 5 generations ~4-5 days.
Before Phase A: one night of 27B for the ladder rebuild (ladder v2 retry + v3).

## Initial results (existing judges, legacy test set, generation 0 drawings)
`scripts/judge/eval_loop_metrics.py` (inference only), figure `ruler/figures/loop_initial.png` (`scripts/judge/figure_loop_initial.py`), data
`data/judge_loop/initial/`. M1 / M2 on the 78 legacy test ladders, M3 on the 434 gate drawings of `coarse_v1` (generation 0). 95% bootstrap intervals.

| judge | M1 description AUC | M2 order | M2 ends null -> finished | M3 Spearman | M3 Pearson | mean p08 on policy |
|---|---|---|---|---|---|---|
| untrained 0.8B | .91 (.88-.94) | .78 (.75-.82) | .76 -> .93 | **.33** (.24-.40) | .20 (.14-.25) | .88 |
| v3_10k | .96 (.94-.97) | .96 (.94-.98) | .03 -> .97 | .29 (.19-.37) | .13 (.06-.19) | .60 |
| v4 (+ hard negatives) | .95 (.93-.97) | .95 (.92-.97) | .10 -> .95 | .14 (.05-.24) | **.44** (.15-.64) | .03 |
| big_v6 (6x data) | .96 (.94-.97) | .97 (.95-.99) | .03 -> .92 | .07 (-.03-.17) | .16 (-.04-.41) | .02 |

- The trained judges pass both requirements; the untrained judge passes M1 and fails M2 (scores almost everything high).
- No trained judge beats the untrained judge on M3 Spearman: training on constructed data made the ranking of real policy drawings worse.
- The generation-0 drawings are nearly all bad for the 27B (mean p27 .037, 86% below .05, 6 of 434 at .5 or more): M3 rests on a handful of
  drawings and mostly ranks noise near zero. v4's Pearson .44 comes from pushing everything to ~0 and letting a few 27B favourites stand out.
