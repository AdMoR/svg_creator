import sys
from svg_drawer.common.config import load_config
from svg_drawer.judge.hrubric import build
cfg = load_config(); cmd = sys.argv[1]
if cmd == "annotate": build.annotate(cfg, limit=int(sys.argv[2]) if len(sys.argv) > 2 else None)
elif cmd == "finalize": build.finalize(cfg)
