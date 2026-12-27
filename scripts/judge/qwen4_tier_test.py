"""Grade adaptive-tier images with Qwen4-35B-A3B (llama-server, OpenAI API) and compare with Haiku grades.
usage: qwen4_tier_test.py [N] ; needs llama-server on :8099"""
import sys, base64, json, re, concurrent.futures as cf, pandas as pd, numpy as np, requests
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
g = pd.read_parquet("data/adaptive/grades.parquet")
rng = np.random.default_rng(0)
parts = []
for t, d in g.groupby("tier"):
    parts.append(d.sample(min(len(d), N // 4 if t != 3 else 90), random_state=0))
s = pd.concat(parts).sample(frac=1, random_state=1).reset_index(drop=True)
PROMPT = """You grade a small icon/illustration rendered from an SVG. The intended subject is: "{subject}".
Give the highest tier that applies:
0 = not recognisable as a {subject} (abstract shapes, noise, or a different object)
1 = resembles a {subject}: the main shape is recognisable but crude or incomplete
2 = looks precisely like a {subject} would be depicted: clear, complete, well-formed
3 = looks like a {subject} with many fine details: rich, well-observed secondary details, textures or shading, beyond a basic icon
Be strict about tier 3. Answer with JSON only: {{"tier": <0-3>, "note": "<8 words>"}}"""
def ask(r):
    b = base64.b64encode(open(f"data/adaptive/png/{r.id}.png", "rb").read()).decode()
    body = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b}},
        {"type": "text", "text": PROMPT.format(subject=r.subject)}]}],
        "temperature": 0, "max_tokens": 60, "chat_template_kwargs": {"enable_thinking": False}}
    try:
        t = requests.post("http://127.0.0.1:8099/v1/chat/completions", json=body, timeout=600).json()["choices"][0]["message"]["content"]
        m = re.search(r'"tier"\s*:\s*(\d)', t); return int(m.group(1)) if m else -1, t
    except Exception as e: return -1, str(e)
with cf.ThreadPoolExecutor(4) as ex: out = list(ex.map(ask, s.itertuples()))
s["q4"] = [o[0] for o in out]; s["q4note"] = [o[1] for o in out]
s.to_parquet("data/adaptive/qwen4_tier.parquet")
v = s[s.q4 >= 0]; print(len(v), "parsed of", len(s))
print(pd.crosstab(v.tier, v.q4, rownames=["haiku"], colnames=["qwen4"]))
print("exact agreement", (v.tier == v.q4).mean(), "within1", ((v.tier - v.q4).abs() <= 1).mean())
from scipy.stats import spearmanr; print("spearman", spearmanr(v.tier, v.q4)[0])
