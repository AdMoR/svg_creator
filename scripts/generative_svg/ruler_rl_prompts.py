"""Prompts for the GRPO test with the 0.8B readability judge: 3 groups x (100 train + 40 eval).
similar = paper prompts (with their own readability item) never used to train/test the judge; furniture / scene = written by Qwen3.8-27B
(llama.cpp :8098) in the paper's style: instruction + readability rubric item. -> data/ruler/rl08/prompts.jsonl {id, group, split, instruction, items:[item1]}"""
import concurrent.futures as cf, json, random, re, sys
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "data/ruler"; OUT = D / "rl08"; OUT.mkdir(exist_ok=True)
N, NTR = 140, 100
FURN = ("armchair, sofa, dining chair, rocking chair, bar stool, bench, ottoman, bean bag, dining table, coffee table, desk, nightstand, dresser, chest of drawers, wardrobe, bookshelf, "
        "TV stand, sideboard, kitchen cabinet, bunk bed, double bed, crib, floor lamp, desk lamp, ceiling lamp, wall mirror, standing mirror, coat rack, shoe rack, umbrella stand, "
        "bathtub, sink, toilet, shower, towel rail, fireplace, radiator, wall clock, grandfather clock, curtains, rug, pillow, vase, potted plant, fridge, oven, washing machine, filing cabinet, office chair, high chair, hammock, folding screen").split(", ")
SCENES = ("kitchen, living room, bedroom, bathroom, home office, classroom, library, cafe, restaurant, bakery, grocery store, city street, park, playground, beach, harbour, mountain valley, forest clearing, farm, "
          "garden, desert, snowy village, train station, airport, bus stop, camping site, lake, castle grounds, construction site, hospital room, gym, swimming pool, art studio, music stage, "
          "market square, zoo, aquarium, space station, underwater reef, vineyard, lighthouse coast, night rooftop").split(", ")


def ask(prompt, seed):
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0.8, "seed": seed, "max_tokens": 500, "chat_template_kwargs": {"enable_thinking": False}}
    for _ in range(3):
        try:
            t = requests.post("http://127.0.0.1:8098/v1/chat/completions", json=body, timeout=600).json()["choices"][0]["message"]["content"]
            j = json.loads(re.search(r"\{.*\}", t, re.S).group(0))
            if all(isinstance(j.get(k), str) and j[k] for k in ("instruction", "title", "description", "guide")) and "0.0" in j["guide"]:
                return j
        except Exception:
            pass
        body["seed"] += 100003
    return None


def write(group, i, subject, ex):
    what = f"an everyday piece of furniture or household item: a {subject}" if group == "furniture" else f"a scene with several elements in a setting: a {subject}"
    p = ("You write tasks for an SVG drawing benchmark. Examples of the expected format:\n" + "\n".join(json.dumps(e) for e in ex) +
         f"\n\nWrite ONE new task about {what}. The instruction is one sentence describing what to draw, with a few concrete visual details (vary them). "
         "The other fields are the concept readability criterion for that exact instruction, in the same style as the examples (title ends with 'Concept Readability'; "
         "the guide gives the bands 0.9-1.0, 0.7-0.8, 0.4-0.6, 0.1-0.3, 0.0). Answer with JSON only: {\"instruction\": ..., \"title\": ..., \"description\": ..., \"guide\": ...}")
    j = ask(p, i)
    return None if j is None else {"id": f"{group}_{i:03d}", "group": group, "subject": subject, "instruction": j["instruction"], "items": [{k: j[k] for k in ("title", "description", "guide")}]}


if __name__ == "__main__":
    rng = random.Random(3)
    used = set()
    for f in [D / "full/drawings.jsonl", D / "series/extra.jsonl", D / "series/extra10k.jsonl"]:
        used |= {json.loads(l).get("id") or json.loads(l).get("pid") for l in f.open()}
    paper = [json.loads(l) for l in (D / "paper_train.jsonl").open()]
    free = [r for r in paper if r["id"] not in used]
    assert len(paper) - len(free) > 9000, f"id match failed: {len(paper) - len(free)}"
    ex = [{"instruction": r["instruction"], **r["items"][0]} for r in rng.sample(free, 3)]
    pick = rng.sample([r for r in free if r["source"] == "icon"], N // 2) + rng.sample([r for r in free if r["source"] != "icon"], N // 2)
    rows = [{"id": r["id"], "group": "similar", "instruction": r["instruction"], "items": r["items"][:1]} for r in pick]
    with cf.ThreadPoolExecutor(4) as pool:
        for group, subs in (("furniture", FURN), ("scene", SCENES)):
            res = [x for x in pool.map(lambda i: write(group, i, subs[i % len(subs)], ex), range(N + 10)) if x][:N]
            print(group, len(res), flush=True); rows += res
    by = {}
    for r in rows: by.setdefault(r["group"], []).append(r)
    for g, L in by.items():
        rng.shuffle(L)
        for k, r in enumerate(L): r["split"] = "train" if k < NTR else "eval"
    (OUT / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for L in by.values() for r in L))
    print({g: len(L) for g, L in by.items()})
