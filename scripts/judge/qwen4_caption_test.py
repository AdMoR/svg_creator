"""Caption rendered SVGs with Qwen4-35B-A3B (llama-server :8099), compare with the dataset description; grid image."""
import io, base64, textwrap, time, requests, pandas as pd
from PIL import Image, ImageDraw, ImageFont
from svg_drawer.common.seeds.render import render_png
d = pd.read_parquet("data/sft_cs/all50k_clean.parquet").sample(8, random_state=7).reset_index(drop=True)
P = ("This image is a rendering of an SVG. Write one caption (1-2 sentences) describing what it depicts: "
     "the main subject, its colours and notable details. No preamble.")
F = ImageFont.load_default(size=13); IMG, W, COLS = 360, 420, 4
cells = []
for r in d.itertuples():
    png = render_png(r.svg, size=IMG); b = base64.b64encode(png).decode()
    t0 = time.time()
    js = requests.post("http://127.0.0.1:8099/v1/chat/completions", timeout=900, json={"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b}}, {"type": "text", "text": P}]}],
        "temperature": 0, "max_tokens": 120, "chat_template_kwargs": {"enable_thinking": False}}).json()
    cap = js["choices"][0]["message"]["content"].strip(); dt = time.time() - t0
    print(r.seed_id, f"{dt:.1f}s", js.get("usage", {}).get("completion_tokens"), "\n  ORIG:", r.description, "\n  QWEN4:", cap, flush=True)
    cells.append((r, Image.open(io.BytesIO(png)).convert("RGB"), cap))
CH = IMG + 260
sheet = Image.new("RGB", (W * COLS, CH * 2), "white"); dr = ImageDraw.Draw(sheet)
for k, (r, im, cap) in enumerate(cells):
    x, y = (k % COLS) * W, (k // COLS) * CH
    sheet.paste(im, (x + (W - IMG) // 2, y + 4)); dr.rectangle([x + (W - IMG) // 2, y + 4, x + (W + IMG) // 2, y + 4 + IMG], outline="#999")
    t = [("DATASET:", "#06c")] + [(l, "#222") for l in textwrap.wrap(r.description, 56)[:5]] + [("QWEN4:", "#c30")] + [(l, "#222") for l in textwrap.wrap(cap, 56)[:6]]
    for i, (l, c) in enumerate(t): dr.text((x + 12, y + IMG + 12 + 15 * i), l, fill=c, font=F)
sheet.save("data/hr/plots/qwen4_captions_q4.png"); print(sheet.size)
