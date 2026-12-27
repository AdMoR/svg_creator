"""Merge a LoRA adapter dir into the base model: python scripts/generative_svg/hr_merge.py <adapter_dir> <out_dir>"""
import shutil, sys
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor
from svg_drawer.common.config import load_config

name = load_config()["policy"]["model"]; ad, out = Path(sys.argv[1]), Path(sys.argv[2])
base = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16)
m = PeftModel.from_pretrained(base, ad).merge_and_unload()
m.save_pretrained(out); AutoProcessor.from_pretrained(name).save_pretrained(out)
for f in ["chat_template.jinja", "generation_config.json"]:
    s = Path(snapshot_download(name)) / f
    if s.exists(): shutil.copy(s, out / f)
print("merged ->", out)
