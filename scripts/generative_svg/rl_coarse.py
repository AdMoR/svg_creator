import sys
from svg_drawer.common.config import load_config
from svg_drawer.generative_svg.rl.train_grpo_coarse import train

if __name__ == "__main__":  # Renderer/vLLM use spawn
    # usage: rl_coarse.py <policy_model> <run_name> [max_steps] [prompts_per_step] [group]
    cfg = load_config(); a = sys.argv
    train(cfg, a[1], "data/checkpoints/judge_v8", a[2], max_steps=int(a[3]) if len(a) > 3 else 300,
          prompts_per_step=int(a[4]) if len(a) > 4 else 8, group=int(a[5]) if len(a) > 5 else 8)
