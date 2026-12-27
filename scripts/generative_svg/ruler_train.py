"""usage: ruler_train.py --run NAME [--steps 200] [--prompts-per-step 16] [--group 8] [--full-ft] ... (see --help)"""
import argparse, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

if __name__ == "__main__":  # vLLM / Renderer use spawn
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--policy", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--rubrics", default=str(ROOT / "data/ruler/paper_train.jsonl")); ap.add_argument("--out", default=str(ROOT / "data/ruler"))
    ap.add_argument("--judge-url", default=os.environ.get("JUDGE_URL", "http://127.0.0.1:8098/v1/chat/completions"))
    ap.add_argument("--steps", type=int, default=200); ap.add_argument("--prompts-per-step", type=int, default=16); ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--max-completion", type=int, default=4096); ap.add_argument("--lr", type=float, default=5e-6); ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--full-ft", action="store_true", help="full fine-tuning (lr capped at 1e-6, as in the paper); default LoRA")
    ap.add_argument("--entropy-coef", type=float, default=1e-3); ap.add_argument("--vllm-mem", type=float, default=0.15)
    ap.add_argument("--judge-workers", type=int, default=16); ap.add_argument("--render-size", type=int, default=512)
    ap.add_argument("--dump-every", type=int, default=10); ap.add_argument("--save-steps", type=int, default=25); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1"); Path(a.out).mkdir(parents=True, exist_ok=True)
    from svg_drawer.generative_svg.rl.train_grpo_ruler import train
    train(a.rubrics, a.policy, a.run, a.out, a.judge_url, lr=a.lr, group=a.group, prompts_per_step=a.prompts_per_step, max_steps=a.steps, max_completion=a.max_completion,
          rank=a.rank, full_ft=a.full_ft, entropy_coef=a.entropy_coef, vllm_mem=a.vllm_mem, judge_workers=a.judge_workers, render_size=a.render_size,
          dump_every=a.dump_every, save_steps=a.save_steps, seed=a.seed)
