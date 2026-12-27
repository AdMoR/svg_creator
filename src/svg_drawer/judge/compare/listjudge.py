"""List judge (idea 1): ONE forward pass per image grades the whole hierarchical rubric.
Prompt = rendered image [+ SVG code] + numbered rubric (indented by level). The assistant turn is `1) ?\n2) ?...`; the
logits at each `?` are read as yes/no (p(yes) = sigmoid(logit(yes) - logit(no)))."""
from __future__ import annotations

import io
from PIL import Image

from svg_drawer.judge.pointwise.infer import yes_no_ids

PROMPT_HEAD = ("You grade a drawing against a hierarchical rubric. Statement lines are indented by level; a detail only counts "
               "if the object it belongs to exists.\n")
PROMPT_CODE = "\nThe drawing is the following SVG code (the image above is its rendering):\n{svg}\n"
PROMPT_TAIL = "\nRubric statements:\n{rubric}\n\nFor every statement answer yes if it is true of the drawing, otherwise no."


def build_text(statements, levels, svg=None):
    rub = "\n".join(f"{'  ' * (int(l) - 1)}{i + 1}) {s}" for i, (s, l) in enumerate(zip(statements, levels)))
    return PROMPT_HEAD + (PROMPT_CODE.format(svg=svg) if svg else "") + PROMPT_TAIL.format(rubric=rub)


class ListJudge:
    def __init__(self, model_name="Qwen/Qwen3.5-0.8B", adapter=None, with_code=False, device="cuda", trainable=False):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch, self.device, self.with_code = torch, device, with_code
        self.processor = AutoProcessor.from_pretrained(model_name); self.tok = self.processor.tokenizer
        self.model = AutoModelForImageTextToText.from_pretrained(model_name, dtype=torch.bfloat16).to(device)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter, is_trainable=trainable)
        self.yes, self.no = yes_no_ids(self.tok)
        self.q_id = self.tok.encode("1) ?", add_special_tokens=False)[-1]

    def build(self, png: bytes, statements, levels, svg=None):
        n = len(statements)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": build_text(statements, levels, svg if self.with_code else None)}]},
                {"role": "assistant", "content": [{"type": "text", "text": "\n".join(f"{i + 1}) ?" for i in range(n))}]}]
        text = self.processor.apply_chat_template(msgs, add_generation_prompt=False, tokenize=False, enable_thinking=False)
        inp = self.processor(text=[text], images=[Image.open(io.BytesIO(png)).convert("RGB")], return_tensors="pt")
        ids = inp["input_ids"][0]
        start = int((ids == self.tok.convert_tokens_to_ids("<|im_start|>")).nonzero()[-1])  # last turn = assistant
        pos = [start + int(j) for j in (ids[start:] == self.q_id).nonzero().flatten()]
        assert len(pos) == n, (len(pos), n)
        return inp, pos

    def logit_diffs(self, png, statements, levels, svg=None, grad=False):
        t = self.torch
        inp, pos = self.build(png, statements, levels, svg)
        inp = inp.to(self.device)
        with (t.enable_grad() if grad else t.no_grad()):
            lg = self.model(**inp, logits_to_keep=t.tensor(pos, device=self.device)).logits[0].float()
        return t.logsumexp(lg[:, self.yes], -1) - t.logsumexp(lg[:, self.no], -1)

    def p_yes(self, png, statements, levels, svg=None) -> list[float]:
        return self.torch.sigmoid(self.logit_diffs(png, statements, levels, svg)).tolist()
