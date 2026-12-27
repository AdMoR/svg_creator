"""Judge inference: p(yes) from the next-token logits of the answer position (no generation).

Token ids for 'yes'/'no' are resolved from the tokenizer at load time (checking both bare and leading-space variants);
p(yes) = softmax over [logit(yes-ids) , logit(no-ids)] using logsumexp across variants.
"""
from __future__ import annotations

import io
from collections.abc import Sequence

from PIL import Image

from svg_drawer.generative_svg.teacher.client import load_prompt


def yes_no_ids(tokenizer) -> tuple[list[int], list[int]]:
    def ids(words):
        out = set()
        for w in words:
            t = tokenizer.encode(w, add_special_tokens=False)
            if len(t) == 1:
                out.add(t[0])
        return sorted(out)

    y, n = ids(["yes", "Yes", " yes", " Yes"]), ids(["no", "No", " no", " No"])
    assert y and n, "could not resolve single-token yes/no ids"
    return y, n


class Judge:
    def __init__(self, model_name: str = "Qwen/Qwen3.5-0.8B", adapter: str | None = None, device: str = "cuda", dtype=None, batch_size: int = 32):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(model_name, dtype=dtype or torch.bfloat16).to(device)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.device, self.bs = device, batch_size
        self.template = load_prompt("svg.judge")
        self.yes, self.no = yes_no_ids(self.processor.tokenizer)

    def build_inputs(self, pngs: Sequence[bytes], statements: Sequence[str]):
        texts, images = [], []
        for png, s in zip(pngs, statements):
            msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.template.format(statement=s)}]}]
            texts.append(self.processor.apply_chat_template(msg, add_generation_prompt=True, tokenize=False, enable_thinking=False))
            images.append(Image.open(io.BytesIO(png)).convert("RGB"))
        return self.processor(text=texts, images=images, return_tensors="pt", padding=True)

    @property
    def _torch_no_grad(self):
        return self.torch.no_grad()

    def p_yes(self, pngs: Sequence[bytes], statements: Sequence[str]) -> list[float]:
        t = self.torch
        out: list[float] = []
        with t.no_grad():
            for i in range(0, len(pngs), self.bs):
                inp = self.build_inputs(pngs[i:i + self.bs], statements[i:i + self.bs]).to(self.device)
                logits = self.model(**inp).logits[:, -1, :].float()
                ly = t.logsumexp(logits[:, self.yes], dim=-1)
                ln = t.logsumexp(logits[:, self.no], dim=-1)
                out += t.sigmoid(ly - ln).tolist()
        return out

    def as_reward_judge(self):
        """Adapter to rl.rewards.JudgeFn: one render, many statements -> p(yes) each (single batched forward)."""
        return lambda png, stmts: self.p_yes([png] * len(stmts), list(stmts))
