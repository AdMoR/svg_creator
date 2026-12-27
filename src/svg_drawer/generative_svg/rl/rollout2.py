"""Multi-round rollout for TRL GRPO (colocated vLLM): generate in rounds of `step` tokens up to `cap`. After each round, finished samples
leave; unfinished samples that look like loops are stopped (reward: incomplete); the rest continue with their exact token prefix."""
from __future__ import annotations

import re

_CMD = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]")


def open_path_cmds(text: str) -> int:
    """Number of path commands in a still-unclosed d="..." attribute at the end of the text (0 if none open)."""
    j = text.rfind(' d="')
    return len(_CMD.findall(text[j:])) if j >= 0 and text.find('"', j + 4) == -1 else 0


def looks_like_loop(ids: list[int], text: str, n: int = 48, reps: int = 4, window: int = 2400, max_cmds: int = 260) -> bool:
    """(a) the last n tokens repeat >= reps times inside the last `window` tokens, or (b) an unclosed path already has > max_cmds commands."""
    if len(ids) > n * reps:
        tail = ids[-window:]; pat = tail[-n:]; cnt = i = 0
        while i <= len(tail) - n:
            if tail[i:i + n] == pat: cnt += 1; i += n
            else: i += 1
        if cnt >= reps:
            return True
    return open_path_cmds(text) > max_cmds


def make_rollout(step: int = 2048, cap: int = 11000, max_cmds: int = 260, dump: str | None = None):
    def rollout(prompts, trainer):
        vg, tok = trainer.vllm_generation, trainer._tokenizer
        eos = {*trainer.eos_token_ids, tok.pad_token_id}
        import time; t0 = time.time()
        pids, _, _ = trainer._tokenize_prompts(prompts)
        n = len(pids); comp = [[] for _ in range(n)]; lps = [[] for _ in range(n)]
        active, killed, log, old = list(range(n)), [False] * n, [], vg.max_completion_length
        try:
            while active:
                cur = len(comp[active[0]]); room = min(step, cap - cur)
                if room <= 0: break
                vg.max_completion_length = room
                _, c, l, _, _ = vg.generate(prompts=[pids[i] + comp[i] for i in active], images=None, num_generations=1)
                nxt = []
                for i, ci, li in zip(active, c, l):
                    comp[i] += list(ci); lps[i] += [x[0] for x in li]
                    if comp[i] and comp[i][-1] in eos: continue
                    if len(comp[i]) >= cap: continue
                    txt = tok.decode(comp[i], skip_special_tokens=True)
                    if looks_like_loop(comp[i], txt, max_cmds=max_cmds):
                        killed[i] = True
                        if dump: open(dump, "a").write(f"--- killed at {len(comp[i])} tok, open cmds {open_path_cmds(txt)}\n{txt[-600:]}\n")
                    else: nxt.append(i)
                log.append((cur + room, len(active), len(nxt)))
                active = nxt
        finally:
            vg.max_completion_length = old
        if dump:
            for i in [j for j in range(n) if not killed[j] and not (comp[j] and comp[j][-1] in eos)][:5]:
                txt = tok.decode(comp[i], skip_special_tokens=True)
                open(dump, "a").write(f"--- UNFINISHED len={len(comp[i])} open_cmds={open_path_cmds(txt)} npaths={txt.count('<path')} head={txt[:200]!r}\n...{txt[-500:]}\n")
        print("[rollout] rounds (upto_tok, active_in, continuing): " + " ".join(map(str, log)) + f" | killed={sum(killed)} mean_len={sum(map(len, comp)) / n:.0f} gen_time={time.time() - t0:.0f}s tok/s={sum(map(len, comp)) / (time.time() - t0):.0f}", flush=True)
        return {"prompt_ids": pids, "completion_ids": comp, "logprobs": lps, "killed": killed}
    return rollout
