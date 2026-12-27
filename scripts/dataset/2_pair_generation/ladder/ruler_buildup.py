"""Hierarchical build-up of a finished SVG: Qwen 27B assigns every path element to one of six stages (coarse to fine);
code assembles the cumulative SVGs, keeping the original paint order, so the last stage is exactly the input.
Needs the 27B server on :8098 (PAR=1 SLOT_CTX=16384 bash ruler/judge_server.sh).
usage: ruler_buildup.py <drawing id> [--out DIR]"""
import sys, json, re, base64, argparse
from pathlib import Path
import requests
ROOT = Path(__file__).resolve().parents[4]
from svg_drawer.generative_svg.rl.svg_harness import Doc, Elem
from svg_drawer.common.seeds.render import render_png

N = 6   # five intermediates + the finished drawing
PROMPT = """A finished SVG drawing was described as: "{q}"

The first image is the finished drawing. It is made of {n} path elements. Each following image shows one element in red over a faded copy of the drawing.
Element table (bbox_pct = x0,y0,x1,y1 in % of the canvas; ink_share = visible share of the element alone):
{table}

Plan how an illustrator would build this drawing up hierarchically, in {stages} cumulative stages.
- Early stages: large shapes, background, silhouette, base and central elements.
- Middle stages: the main features on top of the base.
- Late stages: finer details, peripheral elements, tiny details, top layers, small colour accents and shading.
Each stage should look like a sensible partial drawing. Keep parts that belong to one object together, and keep both members of a symmetric pair in the same stage.
Assign EVERY element id from 0 to {last} to exactly one stage, each stage non-empty. The paint order is fixed by the SVG, so ids only decide when an element appears.
Answer with one JSON object only: {{"stages": [{{"name": "<short>", "ids": [..]}}, ... exactly {stages} entries]}}"""

def b64(png): return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}

def highlight(doc, i):
    faded = Doc(doc.head, doc.elems, doc.wrap, doc.S).svg()
    faded = re.sub(r"(<svg[^>]*>)(.*)</svg>", r'\1<g opacity="0.25">\2</g></svg>', faded, flags=re.S)
    e = doc.elems[i]; red = Elem(re.sub(r'\s*(fill|fill-opacity|opacity|stroke)="[^"]*"', "", e.attrs) + ' fill="#ff0000"', e.cmds, e.transform)
    return render_png(faded.replace("</svg>", red.svg() + "</svg>"), 320)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("pid"); ap.add_argument("--out", default=str(ROOT / "data/ruler/buildup")); a = ap.parse_args()
    r = next(x for x in map(json.loads, open(ROOT / "data/ruler/full/drawings.jsonl")) if x["id"] == a.pid)
    doc = Doc.parse(r["svg"]); n = len(doc.elems); out = Path(a.out) / a.pid; out.mkdir(parents=True, exist_ok=True)
    content = [{"type": "text", "text": "Finished drawing:"}, b64(doc.render(768))]
    for i in range(n): content += [{"type": "text", "text": f"Element {i}:"}, b64(highlight(doc, i))]
    content.append({"type": "text", "text": PROMPT.format(q=r["instruction"], n=n, last=n - 1, stages=N, table=json.dumps(doc.table()))})
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": 8000, "temperature": 0, "chat_template_kwargs": {"enable_thinking": True}}
    j = requests.post("http://127.0.0.1:8098/v1/chat/completions", json=body, timeout=1800).json()
    msg = j["choices"][0]["message"]; txt = msg["content"]; stages = json.loads(txt[txt.index("{"): txt.rindex("}") + 1])["stages"]
    seen = []; clean = []
    for s in stages:
        ids = [i for i in s["ids"] if 0 <= i < n and i not in seen]; seen += ids; clean.append({"name": s["name"], "ids": ids})
    missing = [i for i in range(n) if i not in seen]; clean[-1]["ids"] += missing
    have = []
    for k, s in enumerate(clean, 1):
        have += s["ids"]; (out / f"stage{k}.svg").write_text(doc.svg(only=set(have))); (out / f"stage{k}.png").write_bytes(doc.render(600, set(have)))
    json.dump({"pid": a.pid, "instruction": r["instruction"], "n_elems": n, "stages": clean, "unassigned": missing, "reasoning": msg.get("reasoning_content"), "usage": j.get("usage")},
              open(out / "plan.json", "w"), indent=1)
    print("elements", n, "unassigned", missing, "stages", len(clean), j.get("usage"))
    for s in clean: print(" ", s["name"], s["ids"])
