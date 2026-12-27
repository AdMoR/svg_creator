# RULER-style GRPO for text-to-SVG (Qwen3.5-0.8B policy, Qwen3.8-27B judge)

Reproduces the training recipe of **RULER: Instance-aware Rubric Rewards for SVG Generation** (arXiv 2609.25270) on one A100 40 GB.

```
prompt ──► policy (Qwen3.5-0.8B, LoRA) ──8 rollouts──► SVG ──render 512px──► judge (Qwen3.8-27B, llama.cpp server)
                                                                           scores the 6 rubric items in [0,1]
   reward R = Σ wᵢ·sᵢ / Σ wᵢ   (weights 5 5 5 4 5 5)   ──► GRPO update (group-normalised advantages, no KL)
```

* **Rubrics are not generated here.** The paper released them: HF dataset `hangyuran/RULER` (19,531 icon + 11,206 illustration prompts, each with a
  6-item weighted rubric). `scripts/dataset/0_sources/ruler_import_paper.py` converts it to `data/ruler/paper_train.jsonl` (30,537) and `paper_eval.jsonl` (200 held-out).
* **No SFT.** The policy starts from the base `Qwen/Qwen3.5-0.8B`.
* **Judge** = `unsloth/Qwen3.8-27B-GGUF` UD-IQ4_XS + fp16 vision projector, served by llama.cpp on port 8098 (about 15.3 GB on GPU), many parallel slots.
  The judge sees the instruction, the render and the rubric (no SVG code) and writes a short reason before each score.
* **No external API calls** during setup, training or evaluation (only Hugging Face / GitHub downloads).

## Run it (fresh Ubuntu machine with NVIDIA driver + CUDA toolkit, internet)
```bash
git clone git@github.com:AdMoR/svg_creator.git && cd svg_creator && git checkout ruler-grpo
bash ruler/setup_a100.sh                 # uv env, llama.cpp (CUDA, pinned), weights, paper dataset, ruler/env.sh   (about 20-30 min, about 20 GB download)
SMOKE_ONLY=1 bash ruler/run_train.sh     # starts the judge, scores a few SVGs, checks parsing and timing, then exits
RUN=pilot STEPS=30 bash ruler/run_train.sh        # pilot: read the three things below before the long run
RUN=ruler_v1 STEPS=200 bash ruler/run_train.sh    # main run (auto-resumes after a crash; LoRA merged into data/ruler/ruler_v1/final_merged at the end)
RUN=ruler_v1 bash ruler/run_eval.sh               # held-out: base vs trained, 200 prompts x 2 samples, same judge
uv run python scripts/dataset/0_sources/ruler_paper_check.py 12     # optional: judge sanity check on the paper's reference SVGs (needs the judge server)
```
Options (env): `STEPS`, `PPS` prompts per step (default 16), `GROUP` rollouts per prompt (8), `FULL_FT=1` full fine-tuning instead of LoRA (lr capped at 1e-6),
`EXTRA="--lr 2e-6 --max-completion 4096 ..."` (see `scripts/generative_svg/ruler_train.py --help`), `PAR` / `SLOT_CTX` for the judge server (default 16 slots of 4096 tokens).

## What to read in the pilot (30 steps)
Everything is under `data/ruler/<RUN>/` and `data/ruler/<RUN>.log`; MLflow metrics go to `data/ruler/mlflow.db` (`mlflow ui --backend-store-uri sqlite:///data/ruler/mlflow.db`).
1. **Seconds per step**: `time/judge_s` and the log's `[reward N] ... judge Xs`. The plan assumed 1-1.5 min per step (an estimate); set `STEPS` and `PPS` from the measured value.
2. **Reward spread inside a group**: `rewards.jsonl` and the dumps `stepNNNN/info.txt`. If all 8 rollouts of a prompt get almost the same R there is no learning signal.
3. **Validity**: `reward/valid_frac`, `reward/clipped_frac`, `reward/loop_killed_frac` (a base 0.8B model produces many unfinished SVGs at first; those get reward 0).
Look at the PNGs in `stepNNNN/` (best, middle and worst rollouts with their item scores) to check that high rewards are real drawings, not reward hacking.

## Deviations from the paper (all deliberate)
| Paper | Here | Why |
|---|---|---|
| Policy Qwen3-8B / 4B (full fine-tune) | Qwen3.5-0.8B, LoRA r=64 (`FULL_FT=1` for full) | requested small model; fits next to the judge |
| Judge Qwen3-VL-8B | Qwen3.8-27B, 4-bit weights, fp16 vision | requested; judge prompts are a reconstruction (Appendix H not obtained verbatim) |
| 128 prompts x 8 rollouts per step, PPO mini-batch 64 | 16 x 8 per step, one update per rollout batch | single GPU |
| lr 1e-6 | 5e-6 (LoRA), 1e-6 if `FULL_FT` | LoRA needs a larger rate (as in earlier runs here) |
| max response 4096 | 4096, multi-round generation with loop stopping (`rl/rollout2.py`) | same cap; unfinished = reward 0 |
| entropy coefficient 0.001, no KL | same (`entropy_coef=1e-3`, `beta=0`, `loss_type=grpo`, `scale_rewards=group`) | |
| CairoSVG render 512 | resvg render 512; a blank render (MSE vs white < 1e-4) gets 0 | repo renderer |

## Status of the tests (read before trusting timings)
* Judge client and the 27B model: tested on an RTX 4080 (16 GB) with 2 slots, about 5-6 s per judgment. On the paper's reference SVGs the judge gives
  0.78 against their own rubric, 0.27 against another prompt's rubric and 0.02 for a plain circle (`ruler_paper_check.py`).
* Training, LoRA merge and held-out evaluation: tested for 2 steps on the 4080 with a **mock judge** (`scripts/generative_svg/ruler_mock_judge.py`) and the paper's prompts.
* **Not tested on the A100, and not tested with the real judge and the trainer sharing one GPU.** Budget: judge about 15.3 GB plus KV for the slots, policy vLLM share 0.15 (about 6 GB), LoRA training about 8-10 GB.

## Troubleshooting
* `max_num_seqs (...) exceeds available Mamba cache blocks` (vLLM, hybrid Qwen3.5 model): raise `--vllm-mem` (train) or lower `--max-num-seqs` (eval).
* CUDA OOM at startup: fewer judge slots (stop it with `kill $(cat data/ruler/judge.pid)`, then `PAR=8 bash ruler/judge_server.sh`) or a smaller `--vllm-mem`.
* Judge parse failures appear as `judge_fail` in the log (reward 0 for that rollout). If frequent, raise `max_tokens` in `rl/ruler_judge.py`.
* `run_train.sh` starts the judge server if absent and leaves it running; do not start another GPU-heavy job next to it.

## Files
`ruler/setup_a100.sh`, `ruler/judge_server.sh`, `ruler/run_train.sh`, `ruler/run_eval.sh` · `scripts/ruler_{import_paper,train,merge,eval,smoke,paper_check,mock_judge,make_rubrics}.py`
· `src/svg_drawer/generative_svg/rl/{ruler_judge,train_grpo_ruler,rollout2}.py`. `ruler_make_rubrics.py` (DeepSeek batch, needs `OPENROUTER_API_KEY`) is optional: it writes rubrics for our own caption prompts.
