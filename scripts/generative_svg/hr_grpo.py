import sys
from svg_drawer.common.config import load_config
from svg_drawer.generative_svg.rl.train_grpo_hr import train

if __name__ == "__main__":  # required: Renderer uses spawn workers that re-import this file
    # usage: hr_grpo.py <policy_model|base> <run_name> [max_steps]
    cfg = load_config(); pm = cfg["policy"]["model"] if sys.argv[1] == "base" else sys.argv[1]
    train(cfg, pm, "data/checkpoints/judge_v4", sys.argv[2], max_steps=int(sys.argv[3]) if len(sys.argv) > 3 else 240)
