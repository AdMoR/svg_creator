# Judge <-> policy loop: plan (written 2026-12-27, updated the same day: M3a objective; not started)

Goal: a 0.8B readability judge (Qwen3.5-0.8B + LoRA, P(yes) on rubric item 1) that a GRPO policy cannot fool, measured by how well the judge agrees with
the 27B reference (Qwen3.8-27B) on drawings of the policy trained against it: within one prompt, does the judge prefer the drawing the 27B prefers?
Two base requirements must hold at every step.

## Metrics
| id | name | definition | role |
|---|---|---|---|
| M1 | description AUC | natural drawing scored under its own description vs under 3 other samples' descriptions; AUC of P(yes) | hard requirement |
| M2 | null ladder | ladder "positive edited to null" (level 0 = primitive form ... +P = finished natural drawing): share of level pairs in the right order (and share of ladders fully ordered) | hard requirement (pairwise constraints) |
| M2 ends | | P(null) and P(positive); preferred 0 and 1, acceptable 0.4 / 0.6: the pairwise order matters, the full range does not | loose, reported |
| **M3a** | within-prompt agreement | among pairs of drawings of the same held-out prompt that the 27B clearly separates (\|p27 a - p27 b\| >= .1), share the judge orders the same way | **loop objective** |
| M3b | best-of-n gain | 27B score of the judge's pick per prompt group, scaled random pick = 0, the 27B's own pick = 1 | reported |
| M3c | generation outcome | mean p27 and 27B acceptance rate (p27 >= .2) of the drawings of the policy trained against the judge | the loop's success criterion, one value per generation |
| M3 | global agreement | Spearman / Pearson of p08 vs p27 over all drawings | diagnostic only |

Why within-prompt: GRPO normalises rewards inside each prompt's group of drawings, so only the judge's ranking inside a group moves the policy.
The global correlation mixes prompt difficulty in and, on today's drawings, mostly ranks noise near p27 = 0 (it even ranked the untrained judge first).

- Selection (early stopping, choosing runs) uses the **validation** set only; the **test** set is computed for every run and only reported.
- p27 is never a regression / distillation target. It is used (a) to compute M3a / M3b / M3c and (b) through accept / reject thresholds to label
  pairs (policy pairs, hard negatives) — thresholded labels are allowed (decided 2026-12-27).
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
An extra set is kept when it improves M3a on the generation-0 select drawings without breaking M1 / M2. Thresholds (proposal, fixed after A0 / A1):
M1 >= .90 and M2 order >= .90 on validation, M2 ends P(null) <= .4 and P(positive) >= .6 on average.

## Phase B: loop, at least 5 policy generations
Prompts: GRPO training prompts (train split); mining prompts (another train subset); M3 select prompts (gate "select" half, 60 prompts) and
M3 report prompts (gate "report" half, 60 prompts). **8 drawings per held-out prompt** at a higher sampling temperature (960 per generation, ~12 min
of 27B), so that enough pairs differ clearly in p27 (4 per prompt gave only 70 informative pairs over 120 prompts). Generation 0 = the current
`coarse_v1` drawings (434 valid, 4 per prompt, p27 stored); to be completed to 8 per prompt before Phase A selection.
For g = 1, 2, ... (at least 5):
1. **Judge J(g-1)** meets M1 and M2 on validation (otherwise it is not used).
2. **GRPO**: policy pi(g) from pi(g-1), reward = J(g-1) P(yes) (0 for invalid / blank SVG) (`scripts/generative_svg/ruler_rl08.py train`).
3. **Generate**: pi(g) draws 8 per prompt on the M3 prompts (960) and 4 per prompt on the mining prompts (~1,000 prompts -> 4,000 drawings).
4. **Score**: the 27B scores all new drawings; M3a(g) = within-prompt agreement of J(g-1) with the 27B on pi(g)'s M3-report drawings (how much the
   policy fooled the judge), and of every earlier judge on them (cross-generation table); M3c(g) = mean p27 / acceptance of pi(g).
5. **Judge update J(g)**: new pairs from pi(g)'s mining drawings: accepted vs rejected drawings of one prompt (style-matched), drawings J(g-1)
   liked and the 27B rejects (hard negatives); added to the pool with the earlier generations' pairs (replay). Retrain at the Phase A setting;
   select on M3a of pi(g)'s M3-select drawings, subject to M1 / M2.
6. Report: M1, M2, M3a, M3b, M3c per generation (M3 global as a diagnostic), untrained and previous judges as baselines, examples of the policy's drawings with p08 / p27.

## Cost (estimates)
Judge training ~2.8 s per ladder series (big run): 0.1x ~5-7 h. GRPO per generation ~6-10 h (to measure). 27B: ~5,000 calls per generation, ~1.1 h at 1.3 calls/s.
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

### M3a on every earlier judge (22 judges, same prompt and image size)
M3a / M3b on the generation-0 drawings (120 prompts x 4, only 70 pairs with |p27 gap| >= .1, so intervals are wide). Pass = M1 and M2 >= .90.

| judge | M1 | M2 order | M3a (95% CI) | M3b | global Spearman | pass |
|---|---|---|---|---|---|---|
| v3 small (3 epochs) | 0.96 | 0.95 | 0.76 (0.62-0.88) | 0.53 | 0.36 | yes |
| v3_10k | 0.96 | 0.96 | 0.73 (0.60-0.86) | 0.56 | 0.29 | yes |
| grid g3 | 0.95 | 0.87 | 0.71 (0.58-0.84) | 0.53 | 0.25 | no |
| grid center | 0.97 | 0.86 | 0.69 (0.54-0.82) | 0.53 | 0.21 | no |
| grid g2 | 0.98 | 0.84 | 0.69 (0.53-0.83) | 0.53 | 0.23 | no |
| grid g4 | 0.96 | 0.89 | 0.69 (0.54-0.82) | 0.44 | 0.29 | no |
| grid g6 | 0.95 | 0.85 | 0.69 (0.54-0.82) | 0.52 | 0.23 | no |
| v1 | 0.84 | 0.91 | 0.69 (0.56-0.80) | 0.38 | 0.29 | no |
| grid x1_w_mism | 0.98 | 0.78 | 0.67 (0.51-0.82) | 0.43 | 0.20 | no |
| grid x3_w_adj | 0.98 | 0.78 | 0.67 (0.52-0.82) | 0.44 | 0.19 | no |
| v1 (1k) | 0.77 | 0.95 | 0.67 (0.53-0.79) | 0.38 | 0.30 | no |
| grid g0 | 0.97 | 0.83 | 0.66 (0.50-0.81) | 0.41 | 0.20 | no |
| grid g1 | 0.96 | 0.82 | 0.66 (0.52-0.79) | 0.50 | 0.23 | no |
| grid g5 | 0.98 | 0.81 | 0.66 (0.50-0.81) | 0.54 | 0.23 | no |
| grid g7 | 0.97 | 0.81 | 0.66 (0.52-0.80) | 0.44 | 0.19 | no |
| v2 | 0.82 | 1.00 | 0.66 (0.51-0.79) | 0.34 | 0.19 | no |
| untrained | 0.91 | 0.78 | 0.64 (0.54-0.75) | 0.17 | 0.33 | no |
| grid ctrl_current | 0.97 | 0.80 | 0.64 (0.48-0.80) | 0.42 | 0.17 | no |
| grid x2_w_recol | 0.97 | 0.80 | 0.64 (0.49-0.80) | 0.47 | 0.21 | no |
| grid x4_w_mism2 | 0.98 | 0.76 | 0.63 (0.48-0.79) | 0.41 | 0.18 | no |
| v4 | 0.95 | 0.95 | 0.61 (0.47-0.76) | 0.44 | 0.14 | yes |
| big_v6 | 0.96 | 0.97 | 0.56 (0.43-0.69) | 0.18 | 0.07 | yes |

- Best judges that pass both requirements: v3 small (`listwise_v3`, ladders with wrong-subject levels, 3 epochs) .76 and v3_10k .73; v4 .61
  and big_v6 .56 come last: hard negatives and more data lower M3a (same direction as H17 / H18).
- The loss-grid judges (500 series, 2 epochs) fail M2 (.76-.89); M1 is easy (.95-.98).
- The global Spearman ranks differently (untrained first); it is kept as a diagnostic only.
- No ranking is firm: the top and bottom intervals barely separate. 8 drawings per prompt in the loop are meant to fix this.

### Visual examples of M3a / M3b
![M3 examples](figures/m3_examples.png)
`scripts/judge/figure_m3_examples.py`: 4 generation-0 prompts, v3_10k vs big_v6 vs untrained. Near-ties: share of the 70 separated pairs where the judge's two
scores differ by < .01 — untrained 15, v3_10k 2, v4 31, big_v6 54. big_v6's "agreements" are mostly coin flips between scores of ~0.00
(M3a .56; .51 when near-ties count .5; v3_10k unchanged at .73). GRPO divides by the group's standard deviation, so such tiny gaps still become
full-size advantages: a near-tie is noise for the policy. Proposal: count |p08 a - p08 b| < .01 as a tie (.5) in M3a and report the near-tie share.

