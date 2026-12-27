"""The 0.8B VLM judge: score z = logit(yes) - logit(no) at the answer position, P(yes) = sigmoid(z). Same model and prompt as scripts/judge/ruler_train_pairjudge.Judge."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from PIL import Image

PROMPT = """The image was drawn for this instruction: "{q}"

Criterion: {title}
Description: {description}
Scoring guide: {guide}

Question: judging only this criterion and only from what is visible, does the image satisfy this criterion?
Answer with exactly one word: yes or no."""


@dataclass
class ModelConfig:
    base: str = "Qwen/Qwen3.5-0.8B"
    lora_rank: int = 64
    lora_dropout: float = .05
    image_size: int = 1000
    criterion: int = 1          # rubric item scored (1 = concept readability)
    init_adapter: str | None = None


class Judge:
    LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|out_proj)"

    def __init__(self, cfg: ModelConfig, device: str = "cuda"):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.cfg, self.dev = cfg, device
        self.proc = AutoProcessor.from_pretrained(cfg.base); tok = self.proc.tokenizer
        self.model = AutoModelForImageTextToText.from_pretrained(cfg.base, dtype=torch.bfloat16).to(device)
        self.yes = torch.tensor([tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")], device=device)
        self.no = torch.tensor([tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")], device=device)
        if cfg.lora_rank:
            from peft import LoraConfig, PeftModel, get_peft_model
            if cfg.init_adapter: self.model = PeftModel.from_pretrained(self.model, cfg.init_adapter, is_trainable=True)
            else: self.model = get_peft_model(self.model, LoraConfig(r=cfg.lora_rank, lora_alpha=2 * cfg.lora_rank, target_modules=self.LORA_TARGETS, lora_dropout=cfg.lora_dropout))
            for p in self.model.parameters():
                if p.requires_grad: p.data = p.data.float()
            self.model.enable_input_require_grads(); self.model.gradient_checkpointing_enable()

    @property
    def trainable(self) -> list[torch.nn.Parameter]: return [p for p in self.model.parameters() if p.requires_grad]

    def inputs(self, image, rubric: dict):
        it = rubric["items"][self.cfg.criterion - 1]; img = Image.open(image).convert("RGB").resize((self.cfg.image_size, self.cfg.image_size))
        if hasattr(image, "seek"): image.seek(0)
        txt = PROMPT.format(q=rubric["instruction"], title=it["title"], description=it["description"], guide=it["guide"])
        t = self.proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": txt}]}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
        return {k: v.to(self.dev) for k, v in self.proc(text=[t], images=[img], return_tensors="pt").items()}

    def z(self, image, rubric: dict) -> torch.Tensor:
        lg = self.model(**self.inputs(image, rubric), logits_to_keep=1).logits[0, -1].float()
        return torch.logsumexp(lg[self.yes], 0) - torch.logsumexp(lg[self.no], 0)

    def score_series(self, images: list, rubric: dict) -> torch.Tensor:
        return torch.stack([self.z(im, rubric) for im in images])

    def save(self, path): self.model.save_pretrained(str(path))
