"""Cleaning of the judge_cmp test benchmark with DeepSeek V4.1 Flash (OpenRouter, vision).
 viewport : reference image + instruction -> is the drawing recognizable and uncropped?   (drop sample if not)
 edit     : (image, target statement) for the reference and each edited variant -> yes/no  (keep a pair only if ref=yes and edit=no)
usage: cmp_clean.py <viewport|edit> [workers]; caches in data/judge_cmp/clean/"""
import sys, json, os, time, threading, concurrent.futures as cf
import pandas as pd, requests
from svg_drawer.judge.compare.common import *
stage=sys.argv[1]; W=int(sys.argv[2]) if len(sys.argv)>2 else 8
OUT=CMP/"clean"; OUT.mkdir(exist_ok=True); MODEL="deepseek/deepseek-v4.1-flash-1017"
def llm(parts,max_tokens=200):
    body={"model":MODEL,"messages":[{"role":"user","content":parts}],"max_tokens":max_tokens,"temperature":0,"reasoning":{"effort":"none","exclude":True},"response_format":{"type":"json_object"}}
    for a in range(4):
        r=requests.post("https://openrouter.ai/api/v1/chat/completions",headers={"Authorization":"Bearer "+os.environ["OPENROUTER_API_KEY"]},json=body,timeout=300)
        if r.status_code==200 and r.json().get("choices"): return r.json()["choices"][0]["message"]["content"]
        time.sleep(3*(a+1))
    raise RuntimeError(f"{r.status_code} {r.text[:150]}")
VP="""This image was rendered from an SVG for the instruction: "{q}"
Judge ONLY the rendering. Answer with JSON: {{"recognizable": true|false, "cropped": true|false, "reason": "<max 15 words>"}}
- recognizable: a person could tell what the drawing depicts, from the image alone (false for abstract fragments, a few unexplained shapes, or something that does not look like the instruction).
- cropped: the main subject is cut off by the image border, zoomed in so that only part of it is visible, or occupies a small part of an otherwise empty canvas."""
ST="""Look at the image. Is this statement true of it? Statement: "{s}"
Answer with JSON: {{"verdict": "yes"|"no", "reason": "<max 15 words>"}}"""
I=pd.read_parquet(CMP/"images_test.parquet").set_index("image_id"); S=load_samples().set_index("seed_id")
lock=threading.Lock()
def load(f): return {json.loads(l)["key"] for l in f.open()} if f.exists() else set()
def run(keys,fn,out):
    done=load(out); todo=[k for k in keys if k not in done]; print(stage,"todo",len(todo),flush=True)
    def w(k):
        try: o=fn(k)
        except Exception as e: o={"error":str(e)}
        o["key"]=k
        with lock, out.open("a") as f: f.write(json.dumps(o)+"\n")
    with cf.ThreadPoolExecutor(W) as ex: list(ex.map(w,todo))
if stage=="viewport":
    run(sorted(set(I[I.kind=="ref"].seed_id)),lambda s: json.loads(llm([img_part(open(I.loc[s+"_ref"].png,"rb").read()),{"type":"text","text":VP.format(q=S.loc[s].instruction)}])),OUT/"viewport.jsonl")
else:
    V=I[I.kind=="var"]; keys=[]; 
    for iid,r in V.iterrows(): keys+= [f"{iid}|edit", f"{r.seed_id}_ref|{iid}"]   # edit image, and the reference image for the same target
    def fn(k):
        a,b=k.split("|"); iid=b if a.endswith("_ref") else a; r=I.loc[iid]; st=S.loc[r.seed_id].statements[int(r.target)]
        return json.loads(llm([img_part(open(I.loc[a].png,"rb").read()),{"type":"text","text":ST.format(s=st)}]))
    run(keys,fn,OUT/"edit.jsonl")
