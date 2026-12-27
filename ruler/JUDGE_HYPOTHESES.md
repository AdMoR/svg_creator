# Judge-alignment hypotheses for RULER-style GRPO

## Objective
Measure how well different VLM judges validate RULER rubrics at the **item level**, and whether item-level validity (the judge notices the specific thing that was broken while the other items stay unaffected) predicts GRPO training quality.
Teacher: Qwen3-VL-8B (1000 px, paper H.2 wording, per-item yes/no logits). Student: Qwen3.5-0.8B distilled from the teacher's p(yes). Everything else is an ablation.
First test (kept simple): per-item binary validation; positives = dataset pairs (reference image + own rubric), negatives = mismatched pairs (same image, another prompt's rubric). Later: graded degradations of references as counterfactual negatives (remove a part, recolour, shrink, crop, jitter path coordinates only).
Planned ablations: single vs two thresholds (H6), sigmoid vs bin softmax (H7), BCE only vs +ranking loss (H8/H9), score-only vs reasons (H10), teacher choice (8B vs 27B), render size (512 vs 1000 px).

Goal: find a cheap judge whose rewards rank rollouts like a strong judge, so GRPO of the 0.8B policy trains as well as with the paper's Qwen3-VL-8B judge.
Data: `hangyuran/RULER` (reference SVG + rubric), 100 prompts (50 icon, 50 illustration), "own" = reference vs own rubric, "other" = reference vs another prompt's rubric.
Judge prompt: paper Appendix H.2 verbatim. Script: `scripts/judge/ruler_validate_judges.py`; raw outputs in `data/ruler/validate_paper*/`.

| # | Hypothesis | Status | Evidence / metric |
|---|---|---|---|
| H1 | Render size matters for small-token VLM judges (1 token per 32x32 px). | Supported | Qwen3-VL-8B (Q8_0 GGUF) own R>=0.9: 50% @512 px -> 86% @1000 px (paper filter keeps about 96%). Flat-zero failures 26% -> 3%. |
| H2 | The 27B is calibration-limited, not perception-limited. | Supported | 27B own R>=0.9: 42% @512, 44% @1000; AUC own>other 0.92 -> 0.94. |
| H3 | Qwen3.5-0.8B has working vision but cannot follow the judge task. | Supported | Describes images correctly; as judge: ~80% constant 0.9 vectors, AUC 0.48 @512 / 0.57 @1000, 36% format failures. |
| H4 | The 8B teacher shows a halo effect (one image-level score copied to all six items). | Supported | Constant 6-score vectors on own pairs: 8B 39%, DeepSeek 13%, 27B 2%. Per-item spread 0.10 / 0.20 / 0.23. |
| H5 | Per-item binary grading (one item per call, yes/no, p(yes)) is more informative than a 0-1 score. | To test | Metrics: constant-vector share, spread across items, AUC own>other, within-prompt rank agreement on policy rollouts. |
| H6 | Two cumulative thresholds (>=0.7 and >=0.9) beat a single threshold. | To test | Same metrics as H5; reward = weighted mean of (p7 + p9)/2. |
| H7 | A sigmoid on the yes/no logit is easier to calibrate (temperature + bias) than a softmax over score bins. | To test | Calibration error and within-prompt ranking after temperature scaling on a held-out split. |
| H8 | Within-group ranking, not absolute score, is what GRPO needs; the best judge is the one with the best within-prompt rank agreement. | To test | Spearman within groups of 8 rollouts of the same prompt, vs teacher, 27B, DeepSeek. |
| H9 | A distilled 0.8B student keeps the teacher's ranking and trains GRPO nearly as well as the teacher. | To test | Student vs teacher: item MAE, within-group Spearman, AUC; then short GRPO runs scored by the 27B on held-out prompts. |
| H10 | Score-only student (no reasons, no JSON) is enough; reasons-SFT adds little. | To test (ablation) | Same metrics; judge cost per call. |
| H11 | The teacher's own noise sets the ceiling for the student. | To test | Two teacher runs on the same samples. |

## First-test results (per-item plain yes/no, 8B teacher @1000 px, 100 prompts; scripts `ruler_negatives.py`, `ruler_peritem.py plain`)
Pairs: 100 reference images (positives, own rubric) + 300 mismatched pairs (1 random + 2 hard rubrics per image; the rubric's own instruction is shown). Qwen3.8-27B (text only) checked every negative item: "does this criterion require something a faithful drawing of the image's instruction would not show?"
- Only **37%** of mismatched items are genuine negatives (hard 24%, random 64%; item 5 'rendering finish' 1%); 29% of mismatched pairs have no genuine negative item. Unfiltered mismatch labels would be wrong for most items.
- 8B plain question, p(yes): positives 0.92 (92% items yes); genuine negatives 0.10 (false-yes 9%; hard 17%, random 4%); generic (non-negative) items 0.72 yes (79% on hard, 43% on random).
- Item-level AUC positives vs genuine negatives: **0.97** (items 1,2,3,4,6: 0.95-0.98; item 5 has no negatives). Against all mismatched items 0.80, against generic items 0.70 (expected: those items may pass).
- The 8B does not zero all items of a mismatched pair under the per-item question (all six <0.05 in 10% of pairs, versus 74% with the paper score prompt in the earlier pilot, which used a different sample): supports H4/H5, not yet a controlled comparison.
- Caveats: the 27B check is itself a model judgment (no human labels); n = 100 prompts, one run; positives were never negative-checked (the 8B says no on 8% of positive items).

Known limits so far: n = 100 prompts, one run, no human labels; the 8B ran as a Q8_0 GGUF in llama.cpp; the paper's rubric-item formatting inside the prompt is unspecified (mine: title, weight, description, scoring guide).

## LLM-built negatives for visual-quality items (DeepSeek edits, 20 references, item 3 'silhouette' strong band; scripts `ruler_make_negatives_*.py`)
- Single shot (79 edits, items 3 and 4): composition edits (shrink/shift) are objectively strong (85% of strong edits shrink the subject to <=25% of its box) but the 8B still says the composition item is satisfied (p(yes) 0.95 on subjects <=15% of the box, below 0.5 in 8%): the 8B is nearly blind to composition. Silhouette edits: 55% (mild) / 32% (strong) no visible change, 26% of strong ones lose the subject.
- Multi-round with a DeepSeek vision critic (3 rounds): critic accepts 17/20, but the 8B fails item 3 on only 25% of the final edits (single shot 21%); the critic is optimistic.
- Judge-in-the-loop (8B per-item p(yes) as acceptance + feedback, 4 rounds, DeepSeek $0.11): 0/20 accepted. The 8B fails item 3 in 13 of 60 judged edits and never alone: items 1, 2, 4 or 6 fail with it (mean p(yes) of items 1,2,4,6 when item 3 fails: 0.44/0.31/0.46/0.39 vs 1.0/0.98/1.0/0.81 when it passes). Looking at the images: some edits are destructive (subject gone), others are plausible silhouette degradations that also change style or components, which the judge legitimately lowers. Strict item isolation looks unachievable for item 3; it is not needed for distillation (an edited image plus the teacher's six p(yes) is a valid training pair), only for the item-level counterfactual test.

## SVG harness (DeepSeek chooses elements/operators, code applies and measures; `src/svg_drawer/generative_svg/rl/svg_harness.py`, `scripts/judge/ruler_harness_negatives.py`; 20 references, items 3 and 4, strong band)
- Accepted by the measured rule: item 3 (silhouette) 18/20 (90%), item 4 (composition) 20/20; 1.7 / 1.1 turns on average; 40 episodes cost $0.019 of DeepSeek (rewrite loops: $0.12 and $0.085). The no-ops are gone because the magnitude is measured and guaranteed.
- 8B judge on the accepted edits: item 3 p(yes) 1.00 -> 0.81, flagged (<0.5) 22%, profile pure 13 / co-fail 2 / destroyed 3; item 4 p(yes) 1.00 -> 0.90, flagged 10%, pure 16 / co-fail 1 / destroyed 3. The edits are now objectively strong and mostly pure, so the 8B is the weak link: it gives 1.00 on visibly shredded outlines (leaf, clover, pinwheel). Supports "8B is poorly sensitive to form and composition".
- Caveat: item 4 edits are mostly a centred shrink to 25% (16/20); only 5 shifted off canvas. The rubric's 0.1-0.3 band says "tiny in a corner / severely off-centre", so the acceptance rule should combine shrink with displacement. The 'strong band' labels are my reading of the guide, not human labels.

## Relative negatives for all six criteria, and first pairwise training (positives = 100 dataset references; negatives = harness edits degrading one criterion)
- Builders, 600 episodes each (`scripts/judge/ruler_harness_build.py`; item 2 skipped for 27 single-element drawings). DeepSeek: 527/573 accepted by the measured rule (92.0%), 8B pairwise prefers the original in 91.5%, $0.33, about 3 min. Qwen3.8-27B (local, IQ4_XS): 522/573 (91.1%), 92.7%, about 40 min. Weak spots for both: item 2 acceptance 81% / 78%; item 6 (style) pairwise 69% / 72%. The two builders' edits look nearly identical: the harness operators dominate. User visual check: pending.
- Student training (`scripts/judge/ruler_train_pairjudge.py`, 27B negatives, 415 train / 107 val pairs, 79 / 20 prompts, ranking loss only, LoRA r=32, 2 epochs, adapter `data/ruler/pairjudge/q27_v1`): held-out pairwise accuracy 94.4% zero-shot -> 98.1% (epoch 1) -> 96.3% (epoch 2). The metric is near its ceiling before training.
- Side effects (`scripts/judge/ruler_eval_pairjudge.py`, epoch-2 adapter): negatives with P(yes)<0.5 4% -> 68%, positives >0.5 100% -> 92%; BUT P(yes) drop on the degraded item 0.61 vs 0.51 on the five other items (items 1 and 4: others drop as much or more), and mismatched-rubric AUC fell 0.79 -> 0.67. The ranking-only loss teaches "edited image -> no", not the criterion. Item 6 absolute drop only 0.07.
- Next (proposed): add supervision that forces reading the criterion (mismatched-rubric pairs from the dataset, positive anchor, then within-image target-vs-other ranking), keep these two side-effect checks as gates.

## Pairwise judge v2/v3 and Qwen 27B comparison (held-out)
- v2 (+ wrong-rubric items as ranking pairs, yes anchor 0.5): collapsed to "yes" (nothing pushed to "no").
- v3 (+ "no" label on 27B-verified wrong-rubric items; edits stay relative), all 107 held-out pairs: pair order 95.3%, edits "no" 70%, positives "yes" 85%, P(yes) drop target/other 0.52/0.49, wrong-rubric AUC 0.98. Rubric reading fixed; criterion specificity on edits not fixed.
- 5-drawing test (28 pairs): 27B as judge: pair order 100%, target/other drop 0.67/0.44, wrong-rubric AUC 0.99. v3 full adapter: 89%, 0.48/0.45, 0.99. Untrained 0.8B: 96%, 0.09/0.07, 0.83. Small sample. 27B takes ~170 s per 5 drawings.

## Series (list-wise) readability judge: ladders, hard negatives, grids, scale (Dec 2026)
Scope: one rubric item only (item 1, concept readability), Qwen3.5-0.8B + LoRA, score = P(yes) = sigmoid(logit yes - logit no), one 1000 px image + instruction + criterion. Reference judge: Qwen3.8-27B (llama.cpp :8098, P(yes) from logprobs). Policy for the GRPO gate: `coarse_v1`.
Series = one drawing turned into an ordered ladder: -5 hard negative (v4+), -4 / -3 wrong subject (27B picks the most different of 8 candidates and checks), -2 / -1 noise on the primitive form, 0 primitive ellipse, +1..+P real build-up parts (P >= 3). Loss: ListMLE over the strict order + calibration to level targets (negatives .01-.05, primitive .10, real parts linear to the finished drawing) + range hinge; v4 adds a pairwise term for the hard negative. Test = 78 series; MLflow experiments `svg_drawer/judge_listwise_v2`, `judge_grid_v5`, `judge_big_v6`, `judge_loss_v7`.

| # | Hypothesis | Status | Evidence |
|---|---|---|---|
| H12 | Ordered build-up series teach graded readability (close real steps), not just good vs bad. | Supported on constructed series | v3_10k (6,741 train series, 1 epoch), test: pair acc .961 (untrained .773), close real steps .962, noise .925, wrong-subject .969, full-series exact order .449 (untrained 0), calibration MAE .098 (.49), finished drawing mean P .965. |
| H13 | The judge reads the criterion (not only the picture). | Supported | Wrong-description check: finished drawing P .945 under its own instruction vs .22 under another series' (v4); AUC .927 (v3_10k .922). Order under a wrong description is still partly kept (.49), detail .29. |
| H14 | A judge trained on constructed series is a usable GRPO reward on policy drawings. | **Rejected so far (every variant)** | Gate = 480 `coarse_v1` drawings (120 held-out prompts x 4, 434 valid; groups similar / furniture / scene) scored by the 27B. v3_10k: mean P .533 vs 27B .034, 159 drawings > .8 of which 92% have 27B < .1, Spearman .31, 27B score of best-of-4-by-judge .066 (random .037, 27B pick .088). Small-sample caveat: the 27B itself averages .034 on this policy. |
| H15 | A hard negative (policy drawing the judge accepts and the 27B rejects) closes the gap. | Partly: removes false accepts, adds no signal | v4 (6,902 series, 79% got a hard negative; 24,701 candidates, 27B P < .1): test pair .945, hard-neg accuracy .925, full order .308, cal MAE .093. Gate: only 1 drawing > .8 (v3_10k 159), mean P .023, Spearman .221, pick-by-judge .059, within-prompt pair agreement .81 (36 pairs), within-prompt std ~.025. v3's favourite fakes score .74 under v3 but .10 under v4; v4's best fakes are plain dark / outline shapes (rocket outline .51 on v4, 27B .00). |
| H16 | Loss-term and hyper-parameter tuning fixes the levels / gate. | Rejected | Grid v5 (500 series, 2 epochs, S = mean of 6 terms): 20 runs, S .78-.83, all within noise except image size 672 (-.05) and accumulation 2 (-.025). Main effects on S: lr +.003, rank +.004, margin size -.002, margin weight +.001; the no-margin control .819 vs margin runs .808-.828. Best x2_margin (lr 3e-5, rank 64, margin .3, weight 3) S .830; test pair .869. Gate Spearman .22-.27 in every run, mean P ~.04-.05. |
| H17 | More epochs on the same series help. | Partly | final_x2_3ep (all 6.7k series, 3 epochs, best config): test pair .956, close steps .957, hard-neg .901, full order .385, finished P .916. Gate Spearman fell with epochs (.221, .200, .159; report half .084), mean P .019, 0 drawings > .8: more fit on the constructed series, less transfer. |
| H18 | 6x more data (ColorSVG + all unused paper drawings) and early stopping on validation loss fix transfer. | Rejected | See "Big run" below. |

### What the judge scores high (visual check, 12 + 8 examples)
- v3_10k-era and 3-epoch judge: large filled black silhouettes ("winged creature" of black wedges, spiky "gear", glasses as two rectangles) get .3-.83 although the 27B gives .01-.03; the right lightning bolt gets only .39. Furniture / scene drawings score near 0.
- Big-run judge (below): same pattern. Top by judge: green outline "whimsical illustration" .71 (27B .00), black spiky gear .61 (.01), black "winged creature" .55 / .43 / .37 (.01-.03), cartoon robot .46 (27B .68, the only agreement). Top by the 27B: lightning bolts .81 / .80 -> judge .40 / .01, thermometer .76 -> .03, rocket .70 -> .00, dressers .59 / .40 -> .00, lighthouse .41 -> .00.
- Interpretation (hypothesis, not yet tested): the judge learned instruction-independent shortcuts of the constructed series (bold dark opaque centred shape = finished) and scores coloured multi-part real drawings as unfinished. Tests planned: mismatched-instruction negatives, hue-shift invariance (loss grid v7).

### Big run (v6): data scale + early stopping
- Data: ColorSVG-100K train, 50% (44,861 drawings, seed 0). Qwen3.8-27B looked at each render + category and wrote instruction + readability item in the paper's format (`scripts/dataset/0_sources/ruler_csvg_rubrics.py`): 33,786 tasks (14% unusable SVG, ~11% bad format), ~0.31 drawings/s with 4 slots (the 27B only fits 4 slots on the 16 GB GPU; 16 slots OOM). Plus 20,397 unused paper drawings (the 140 GRPO prompts held out).
- Series: 45,788 ladders (22,703 ColorSVG, 23,085 paper). Main loss of ColorSVG drawings: parser does not reproduce the SVG (9,956 of the rejects overall), single shape 7,224. Hard negatives for 27,642 of 32,609 new series (85%; 121,241 policy candidates, 41,546 27B checks, ~9 h). Training set 39,099 series (+400 validation, 78 test), ~30 h per epoch.
- Training (`ruler_train_listwise6.py`): validation every 0.25 epoch, patience 0.5 epoch, best-EMA weights kept, resumable. Val loss .611 / .575 / **.513 (epoch .75)** / .564 / .652 -> stopped at 1.25 epochs (35.8 h). Selection score on the proxy rose to .848 while val loss rose: the two disagree.
- Test (78 series): pair .957, close steps .975, noise .934, across .985, wrong subject .928, hard-neg .960, full order .359, Spearman .949, cal MAE .117, range >= .8 .91, finished P .923, hard-neg P .014, margin ok .962.
- Gate: Spearman .15 overall (similar .11, furniture .03, scene .26; halves .115 / .033), mean P .013, 0 drawings > .8, 27B score of best-of-4-by-judge .046 (random .037, 27B pick .088). Policy-drawing transfer did not improve with 6x data; best series metrics only slightly above v4 / the 3-epoch run.

### Read-across (what the paper can claim today, and what it cannot)
- Can claim: ordered build-up series + calibration give a 0.8B judge that separates fine levels, wrong subjects and policy-style hard negatives on constructed data; the judge reads the criterion; hard negatives remove false accepts. Cost figures: 27B task writing ~0.31/s, series ~22 h per 45k, hard negatives ~9 h picking per 32k.
- Cannot claim: usefulness as a GRPO reward. No variant ranks real policy drawings like the 27B (Spearman <= .31; selection gain over random ~0).
- Missing: downstream GRPO with this judge, human or independent-frontier labels on policy drawings, 2B / 4B judge, held-out ColorSVG split for the judge.

### Related work (found by web search, snippets only; verify before citing)
RULER (arXiv 2609.25270, Qwen3-VL-8B frozen judge, six-item rubrics), RLRF 2505.20793, Reason-SVG 2505.24499, verifiable-reward SVG 2509.05208, CTRL-S 2603.16189, SVG-Score 2609.03806 (VLM judge for text-to-SVG with SFT+RL), VectorGym 2603.29852, SVGEval 2608.01977, Rubrics as Rewards 2507.17746, Small LMs as judges for rubric RL 2608.30005, Z-Reward 2606.09076 (score-distribution distillation), CheckDistill 2610.26740, YOFO 2511.16600 (yes/no logits), "One Token to Fool LLM-as-a-Judge" 2507.08794 (adversarial negatives), reward hacking in T2I RL 2601.03468, VLM judges rank but cannot score 2604.25235, SketchAgent 2411.17673, process-reward sketch GRPO 2603.19500. No paper found combining a small P(yes) judge, ordered build-up ladders, hard negatives and a gate against a large judge.
Planned ablations for a paper: negative types (wrong-subject, noise, hard) one at a time; loss terms (ListMLE, calibration, margin, range); data scale / source (1.2k, 6.7k, 39k; paper vs ColorSVG); judge size (0.8B vs 2B / 4B) and resolution (672 vs 1000 px, already -.05); baselines (untrained 0.8B, 27B, CLIP / DINO, regression-only); downstream GRPO per judge.

### In progress / next
- **Judge <-> policy loop (plan 2026-12-27, not started)**: `ruler/JUDGE_LOOP_PLAN.md`, site page `/judge-loop/`. M1 description AUC and M2 null-ladder order as requirements, M3 = Spearman p08 vs p27 on the current policy's drawings as objective, >= 5 GRPO generations. Initial results: trained judges pass M1/M2 (.95-.96); M3 untrained .33 > v3_10k .29 > v4 .14 > big_v6 .07 (generation-0 drawings, 86% with p27 < .05). **Objective changed to M3a** (within-prompt agreement, what GRPO uses): over 22 earlier judges, best passing ones v3 small .76 and v3_10k .73, untrained .64, v4 .61, big_v6 .56 (only 70 informative pairs; intervals ±.13). Loop will draw 8 per held-out prompt.
- Loss-balance grid (`scripts/judge/ruler_train_listwise7.py`, `scripts/judge/ruler_grid7.py`, `ruler/run_lossgrid.sh`, outputs `data/ruler/lossgrid/`): natural-positive hinge (P >= .8), ranking weight, sample-type ratios (negative / hard-negative keep rate, ColorSVG share), then 10 follow-ups with new sub-losses (mismatched instruction, hue-shift invariance, adjacent-level margin, others). S adds a gate AUC term (27B >= .1; only 5 of 216 selection-half drawings reach .3, 23 reach .1).
- Proposed fix for H14: train on 27B-scored policy drawings. First step done: policy pairs (accepted vs rejected policy drawing, same prompt) and the
  `style_matched_contrast` loss, see "Dataset" below; config `configs/judge/policy_contrast.yaml`, grid `configs/judge/grids/data_mix.yaml` (not run yet).
- Loss-balance grid v7 stopped after 14 runs (S .660-.710, base .691, gate differences inside noise); remaining follow-ups not run.

## Dataset (judge training data, state 2026-12-27)
Figure: `ruler/figures/policy_pairs.png` (pipeline, two real examples, funnel), made by `scripts/dataset/3_dataset_mix/figure_policy_pairs.py`.
Dataset pipeline in stages (`scripts/dataset/README.md`): `0_sources/` (import, rubrics), `1_sample_tagging/`, `2_pair_generation/` (one
`PairGenerator` subclass per kind of negative, plus `ladder/` builders and policy pairs), `3_dataset_mix/` (manifest, report, figures). Library code in
`src/svg_drawer/dataset/` (`samples`, `tagging`, `pairs`, `mix`); training series, strata and mix in `src/svg_drawer/dataset/mix/series.py`.
Base unit = the **natural sample** (natural SVG + prompt): 64,283. Every tag and pair keys on its id.

![dataset summary](figures/dataset_summary.png)
Summary with data shares: `ruler/figures/dataset_summary.png` (`scripts/dataset/3_dataset_mix/figure_dataset_summary.py`, reads the manifest). Shapes bins 1 and 40+ are 2% each (unlabelled in the bar).

### Stage 1: sample tags (all 64,283 samples, `data/dataset/tags.jsonl`)
![tagging histograms](figures/tagging_histograms.png)
- Colour (distinct non-grey fill / stroke colours in the SVG text): bw 15,463 (14.2k of them paper: colour and dataset are confounded), mono 8,347,
  few (2-4) 26,780, multi (5+) 13,693.
- Shapes (a path counts once per subpath; bins from the histogram, paper quartiles 4/7/15, ColorSVG 7/12/18): 1: 1,393, 2-4: 11,338, 5-9: 18,093,
  10-19: 21,090, 20-39: 11,236, 40+: 1,133.
- Semantic (14 categories, zero-shot with local all-MiniLM-L6-v2 on the concept + instruction, exemplar words per category): tool_object 10,941,
  food_drink 7,054, nature_weather 6,327, animal 5,590, sign_symbol 5,477, shape_pattern 5,319, device 4,714, clothing 4,295, vehicle 3,906,
  plant 3,363, sport_game 2,540, building 2,051, person 1,740, scene 966. Confident 33,062 (51%); uncertain = multi-concept titles or ambiguous words
  ("tank", "Hand Holding Cloud"). Good enough to mix and filter, not to report per-category science; a 27B text pass would be the upgrade.

### Stage 2: pair kinds (`data/dataset/pairs/<kind>/`)
| kind | negative | labeler | status |
|---|---|---|---|
| `policy` | 27B-rejected policy drawing vs 27B-accepted one, same prompt | (mining) | 6,986 samples, 9,448 pairs (all splits) |
| `hard_edit` | smallest SVG edit the 27B rejects (bisection over 6 strengths per operator); strongest accepted edit kept as a readable edited positive | 27B | code ready; pilot not run. Editable: 45,788 multi-shape + 7,224 single-shape (no drop / scramble); 9,956 non-path SVGs not editable |
| `noise` | heavy corruption of the natural SVG | - | pilot 100 |
| `wrong_subject_matched` | another prompt's SVG with the same colour class / shape bin / dataset, different confident semantic category | - | pilot 100 (49 pairs; skipped when the own category is uncertain) |
| `wrong_subject_single` | for ladder-less single-shape samples: another single-shape natural SVG, same colour class, concept cosine < .3 (MiniLM), different category when both confident | - | full: 7,799 samples, 15,595 pairs (bw 78%, mono 19%); `ruler/figures/wrong_subject_single.png`. Positives unverified (a few naturals read poorly). Not trainable yet: no ladder -> no Series |
Pilot contact sheet: `ruler/figures/pair_kinds_pilot.png` (policy, noise, wrong_subject_matched; a hard_edit dry run with an offline ink stand-in instead of the 27B checked the mechanics only and was deleted).
Training: `data.pair_kinds: [kind]` + loss `pair_contrast:<kind>`; metric `extra_pair_accuracy_<kind>`. GPU smoke run with `policy` passed.

### Stage 3: what each sample offers (`data/dataset/manifest_report.md`)
![pair distribution](figures/pair_distribution.png)
By pair type (`scripts/dataset/3_dataset_mix/figure_pair_distribution.py`): ladder types (build-up part 172,797 pairs, wrong subject 79,154, noise
79,154, primitive 39,577) cover the same 39,577 samples (62%); mining hard negatives 33,099 (51%); policy pairs 6,986 samples / 9,448 pairs (11%);
generated kinds are pilots only (noise 100, wrong_subject_matched 49, hard_edit 0). Skew vs all samples: every built type lacks black-and-white
(-10 to -16 points) and 2-4-shape drawings (-10), and has no single-shape drawing; policy pairs are also ColorSVG-heavy (66% vs 53%).
- Ladders cover 39,577 of 64,283 samples; none of the 1,393 single-shape SVGs, and only 5,752 of 15,463 black-and-white ones (37%, vs 70% for few /
  81% for multi). Policy pairs: bw 569, mono 652, few 3,594, multi 2,171. The current base is therefore skewed toward coloured, multi-shape drawings.
- Missing ladders (24,706): parser check 9,956 (all ColorSVG), single shape 7,224, only 2 build-up steps 6,208, noise target 721,
  < 2 visible steps 551, other 46. Fixes 2026-12-27 (code only; rebuild needs the 27B): (1) the SVG editor rounded coordinates to 2 decimals,
  too coarse on ColorSVG's 100-unit canvas; precision now scales with the canvas (1000-unit output unchanged) and 9,408 of the 9,956 pass
  (441 still mismatch, 107 single shape); `ruler_series2.py --retry "parser mismatch"` rebuilds them. (2) 2-step ladders are accepted
  (`min_positive_levels` 2, series v3 and manifest too): every pair is usable. (3) Val ids frozen in `data/dataset/val_series.json`
  (`freeze_val.py`, identical to the previous val set), so growing the data does not change val. Expected ladders: ~55.2k of 64,283 (86%).
- `data.tag_filter` and `data.base_tag_shares` (one tag at a time, fixed order so smaller shares stay subsets) can rebalance it once more pairs exist.

![policy pairs](figures/policy_pairs.png)

### From natural SVG to training sample
1. **Natural SVG**: a human-made drawing from RULER (paper, Icon 19k + Illustration 11k) or ColorSVG-100K.
2. **Prompt + rubric**: RULER ships them; for ColorSVG the 27B looked at the render + category and wrote instruction and readability item
   (`ruler_csvg_rubrics.py`, 50% of the train split sent, 11,214 failed).
3. **Ladder (series)**: from the natural SVG, ~11.5 images for the same prompt: wrong subject x2 (other prompts' SVGs), noise x2, primitive,
   build-up parts (~4.5), finished = the natural SVG (`ruler_series*.py`). Only one image per ladder is a distinct natural SVG.
4. **Policy drawings**: `coarse_v1` draws the prompt (it reads only the text, never the SVG), ~3.7 drawings per prompt (`ruler_hardneg.py gen`).
5. **27B label**: Qwen3.8-27B (llama.cpp :8098), one greedy call, question `Q_PLAIN` (instruction + item-1 title, description, guide; "does the image
   satisfy this criterion? yes or no"), P(yes) = p(yes) / (p(yes) + p(no)) from the top-20 logprobs.
   **Accepted = P(yes) >= .2, rejected = P(yes) < .2.** The line is the mining threshold (`--max-p27 .2`); it means "not clearly rejected", not "good"
   (the 27B still leans no at .2; gate mean P is .03, 10 of 434 drawings reach .3). In the figure, accepted drawings look only slightly better than
   rejected ones.
6. **Hard negative** (ladder level -5): a policy drawing the old judge v3_10k liked (p08 > .5) and the 27B rejected (`ruler_hardneg.py pick`).
7. **Policy pair**: for one prompt, a 27B-accepted and a 27B-rejected policy drawing. Same prompt, same policy, same style: only the content
   separates them. Feeds `style_matched_contrast`; removes the "policy style = bad" shortcut of hard negatives paired with human positives.

### How the accepted drawings were obtained
`pick` asked the 27B about candidates in descending p08 order and stopped at the first rejection (max 4 calls). Every candidate asked before the hit
was therefore accepted; the replay (`build_policy_pairs.py recover`) reproduces all 33,099 saved hard negatives exactly. Limits: the recovered
accepted drawings have no score (only "P >= .2 or the request failed"; failures unknown, likely few), and all have p08 > .5 (drawings the old judge
liked), so they are harder and less typical than GRPO rollouts.

### Funnel (counts)
| step | count | why it stops there |
|---|---|---|
| natural SVGs in the sources | ~120,700 | RULER 30,737 + ColorSVG train 90,000; only 50% of ColorSVG sent to rubric writing |
| with a prompt (rubric) | 64,283 | paper 30,497, ColorSVG 33,786 (11,214 failed) |
| with a ladder series | 39,577 | paper 19,041, ColorSVG 20,539; 24.7k prompts never got a ladder (not investigated) |
| prompts with policy drawings | 39,511 | mining ran only on ladder prompts |
| policy drawings generated | 145,942 | ~3.7 per prompt |
| labelled by the 27B | 49,095 | stop at the first rejection, max 4, only p08 > .5 (3,401 prompts never checked) |
| prompts with an accepted drawing | 9,997 | 15,996 accepted drawings |
| prompts with accepted + rejected | 6,986 | 9,047 pairs: train 6,679, val 300, test 7; ColorSVG 66% of the train base (4,430 / 2,249) |

### Strata and splits
Each series belongs to one stratum by the pair-based terms it can feed (`STRATA` in `data.py`):

| stratum | series has | feeds | train pool | val (fixed) | test |
|---|---|---|---|---|---|
| `policy_pair` (**base**) | hard negative + accepted policy drawings | `style_matched_contrast`, `hard_negative_rank`, ladder terms | 6,679 | 300 | 7 |
| `hard_negative` | hard negative only | `hard_negative_rank`, ladder terms | 25,960 (3.9x base) | 100 | 53 |
| `ladder_only` | no hard negative | ladder terms | 6,360 (0.95x base) | 100 | 18 |

- Validation: one fixed shuffle, the first `val_per_stratum[k]` series of each stratum; identical for every run and seed, disjoint from every train
  set; metrics logged whole (`val/...`) and per stratum (`val_policy_pair/...`). Test = 78 paper series (7 policy pairs: cannot measure the style term).
- Train (base mode, `data.extra`): base = `base_fraction` x all policy_pair series; each extra stratum adds `share x base size` series, read in a fixed
  order so a smaller share is a strict subset of a larger one. Legacy mode (`extra: null`, reference.yaml): 500 series from the natural pool.

### Samples per loss term
| term | one sample | base (6,679 series) | base + 50% hn + 25% lo (11,689) | whole pool (39,099, legacy) |
|---|---|---|---|---|
| `style_matched_contrast` | (accepted, rejected) policy drawings | 9,047 | 9,047 | 9,021 |
| `hard_negative_rank` | (positive level, hard negative) | 43,189 | 64,694 | 209,951 |
| `level_pair_rank` | two levels of different groups | 326,947 | 564,358 | 1,875,658 |
| `calibration` | image with a target | 69,905 | 119,876 | 398,872 |
| `positive_floor`, `wrong_instruction` | finished drawing | 6,679 | 11,689 | 39,099 |

The main term has by far the least data, and one accepted drawing is sampled per series per pass (`data.policy_positives_per_series`).

### Growing the base (prepared, not run)
`build_policy_pairs.py score` labels the 96,847 never-checked candidates (best p08 first, stop when a series has both sides, max 4 calls, exact
P(yes) kept in `policy_scores.jsonl`); `build` merges (`--accept`, `--reject` thresholds; a scored rejection stands in as hard negative where mining
found none, marked `hard_negative_source: scored`). Dry run: 31,661 series to query. Cost: the 27B fits 4 slots on the 16 GB GPU; mining ran at
1.3 calls/s with 2 threads, so ~13-20 h for the 97k. Further options: more drawings per prompt (pairs per prompt = accepted x rejected; e.g. 8 more
drawings on the 39.5k prompts ~ 220k calls, ~1.5-2 days) and more prompts (24.7k with a rubric but no ladder need a pair-only sample type; 45k ColorSVG
never processed). Pairs of one prompt are not independent: count prompts with both sides, not pairs. With exact scores, stricter pairs become
possible (e.g. accepted >= .5, rejected < .1) and graded within-prompt ranking (the quantity GRPO uses).
Proposed next step (not approved yet): 500-series pilot of `score` to measure the 27B acceptance rate and speed.

