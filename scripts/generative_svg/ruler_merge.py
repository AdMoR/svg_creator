"""Merge a LoRA adapter into the base model: ruler_merge.py <adapter_dir> <out_dir> [base=Qwen/Qwen3.5-0.8B]"""
import sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
ad, out = sys.argv[1], sys.argv[2]; base = sys.argv[3] if len(sys.argv) > 3 else "Qwen/Qwen3.5-0.8B"
m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16); m = PeftModel.from_pretrained(m, ad).merge_and_unload()
m.save_pretrained(out); AutoTokenizer.from_pretrained(base).save_pretrained(out); print("merged ->", out)
