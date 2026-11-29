import json, glob, pathlib
o=pathlib.Path("data/sft_cs/sub"); ok=bad=0; n=0
for f in sorted(o.glob("out/b*.jsonl")):
    b=json.load(open(o/"batches"/f.name.replace(".jsonl",".json")))
    ids={x["seed_id"] for x in b["items"]}
    r=[json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    good=ids=={x["seed_id"] for x in r} and all(4<=len(x["description"].split())<=30 for x in r)
    ok+=good; bad+=not good; n+=len(r)
    if not good: print("BAD",f.name,len(r),len(ids))
print("files ok",ok,"bad",bad,"captions",n)
