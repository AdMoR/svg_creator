"""Policy pairs for the judge: for one prompt, a coarse_v1 drawing Qwen 27B accepted and one it rejected (same prompt, same policy, same style).

  build_policy_pairs.py recover   replay the hard-negative mining (ruler_hardneg.py pick) to recover the drawings 27B accepted before the hit
  build_policy_pairs.py score     ask 27B (:8098) about candidates the mining never checked, until a series has both sides (resumable)
  build_policy_pairs.py build     merge recover + score -> data/ruler/hardneg/policy_accepted.jsonl (read by svg_drawer.judge.experiment.data)

recover: `pick` asked 27B about each series' candidates in descending p08 order (tags coarse then coarse2, stable sort) and stopped at the first one
with P(yes) < 0.2 (the hard negative), at most 4 calls. Every candidate asked before the hit was accepted (P >= 0.2, or a failed request); for
series without a hit all `calls` asked candidates were. The replay must reproduce every saved hard negative, else nothing is written.

score: per series, the unchecked candidates in descending p08 order; stops when the series has an accepted and a rejected drawing, or after
--max-calls. Every 27B answer is kept with its exact P(yes) in policy_scores.jsonl (graded labels for later use).

build: accepted = recovered + scored P >= --accept; rejected = the mining hard negative, else the lowest scored P < --reject.
Output rows {pid, split, accepted: [paths], hard_negative: path | null, hard_negative_source: mining | scored, n_scored}.
"""
import argparse
import collections
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder"), str(ROOT / "src")]
D = ROOT / "data/ruler/hardneg"
TAGS = ["coarse", "coarse2"]   # order used by the pick run
SCORES = D / "policy_scores.jsonl"; RECOVERED = D / "policy_recovered.jsonl"; OUT = D / "policy_accepted.jsonl"


def path_of(r): return f"cand/{r['tag']}/{r['name']}.png"


def candidates():
    c = {}
    for tag in TAGS:
        for line in (D / "cand" / tag / "rows.jsonl").open():
            r = json.loads(line)
            if "p08" in r: c.setdefault(r["pid"], []).append({**r, "tag": tag})
    return {p: sorted(v, key=lambda r: -r["p08"]) for p, v in c.items()}


def hardneg(): return {h["pid"]: h for h in map(json.loads, (D / "hardneg.jsonl").open())}


def recover(a):
    C = candidates(); out, mismatched = [], 0
    for pid, h in hardneg().items():
        c = C.get(pid, [])
        if h.get("path"):
            k = h["calls"] - 1
            if k >= len(c) or path_of(c[k]) != h["path"]: mismatched += 1; continue
        else: k = h["calls"]
        out.append({"pid": pid, "split": h.get("split") or (c[0]["split"] if c else None), "checked": [path_of(r) for r in c[:h["calls"]]], "accepted": [path_of(r) for r in c[:k]],
                    "hard_negative": h.get("path"), "hard_negative_p27": h.get("p27")})
    if mismatched: sys.exit(f"replay does not match {mismatched} hard negatives: candidate order changed, not writing")
    RECOVERED.write_text("".join(json.dumps(r) + "\n" for r in out))
    print(f"recovered {sum(len(r['accepted']) for r in out)} accepted drawings over {sum(bool(r['accepted']) for r in out)} series -> {RECOVERED}")


def state():
    """pid -> (has accepted, has rejected, set of checked paths), from recover + scores so far."""
    rec = {r["pid"]: r for r in map(json.loads, RECOVERED.open())}
    sc = collections.defaultdict(list)
    if SCORES.exists():
        for r in map(json.loads, SCORES.open()): sc[r["pid"]].append(r)
    return rec, sc


def score(a):
    from ruler_peritem import Q_PLAIN, img, p_yes, post
    from svg_drawer.dataset.mix.series import load_series, stratum
    tr, te = load_series(3, True, True); S = {s.pid: s for s in tr + te}
    C = candidates(); rec, sc = state()
    strata = set(a.strata.split(","))

    def need(pid):
        r = rec.get(pid, {}); got = sc.get(pid, [])
        acc = bool(r.get("accepted")) or any(x["p27"] is not None and x["p27"] >= a.accept for x in got)
        rej = bool(r.get("hard_negative")) or any(x["p27"] is not None and x["p27"] < a.reject for x in got)
        done = set(r.get("checked", [])) | {x["path"] for x in got}
        todo = [c for c in C.get(pid, []) if path_of(c) not in done]
        return acc, rej, todo, len(got)

    order = [p for p in S if stratum(S[p]) in strata and p in C]
    if a.limit: order = order[:a.limit]
    jobs = []
    for pid in order:
        acc, rej, todo, n = need(pid)
        if not (acc and rej) and todo and n < a.max_calls: jobs.append(pid)
    print(f"score: {len(jobs)} series to query (strata {sorted(strata)}), up to {a.max_calls} calls each", flush=True)
    if a.dry: return

    def one(pid):
        s = S[pid]; item = s.rubric["items"][0]; rows = []
        while True:
            acc, rej, todo, n = need(pid)
            acc = acc or any(x["p27"] is not None and x["p27"] >= a.accept for x in rows); rej = rej or any(x["p27"] is not None and x["p27"] < a.reject for x in rows)
            todo = [c for c in todo if path_of(c) not in {x["path"] for x in rows}]
            if (acc and rej) or not todo or n + len(rows) >= a.max_calls: return rows
            c = todo[0]; png = (D / path_of(c)).read_bytes()
            body = {"messages": [{"role": "user", "content": [img(png), {"type": "text", "text": Q_PLAIN.format(q=s.rubric["instruction"], title=item["title"], description=item["description"], guide=item["guide"])}]}],
                    "temperature": 0, "max_tokens": 1, "logprobs": True, "top_logprobs": 20, "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
            r = post("http://127.0.0.1:8098/v1/chat/completions", body)
            rows.append({"pid": pid, "split": s.split, "path": path_of(c), "p08": c["p08"], "p27": p_yes(r) if r else None})

    t0 = time.time(); n_calls = 0
    with cf.ThreadPoolExecutor(a.threads) as ex, SCORES.open("a") as f:
        for i, rows in enumerate(ex.map(one, jobs)):
            for r in rows: f.write(json.dumps(r) + "\n")
            f.flush(); n_calls += len(rows)
            if (i + 1) % 200 == 0: print(f"score {i + 1}/{len(jobs)} series, {n_calls} calls, {n_calls / (time.time() - t0):.2f} calls/s", flush=True)
    print(f"score done: {n_calls} calls in {time.time() - t0:.0f}s", flush=True)


def build(a):
    rec, sc = state(); out = []; src = collections.Counter()
    for pid in set(rec) | set(sc):
        r = rec.get(pid, {}); got = [x for x in sc.get(pid, []) if x["p27"] is not None]
        acc = list(r.get("accepted", [])) + [x["path"] for x in got if x["p27"] >= a.accept]
        rej = sorted([x for x in got if x["p27"] < a.reject], key=lambda x: x["p27"])
        hn, hs = (r["hard_negative"], "mining") if r.get("hard_negative") else ((rej[0]["path"], "scored") if rej else (None, None))
        if not acc: continue
        split = r.get("split") or (sc[pid][0]["split"] if sc.get(pid) else None)
        out.append({"pid": pid, "split": split, "accepted": acc, "hard_negative": hn, "hard_negative_source": hs, "n_scored": len(got)}); src[hs] += 1
    OUT.write_text("".join(json.dumps(r) + "\n" for r in sorted(out, key=lambda r: r["pid"])))
    print(f"{len(out)} series with accepted drawings ({sum(len(r['accepted']) for r in out)}), with a rejected one: {sum(r['hard_negative'] is not None for r in out)} "
          f"(mining {src['mining']}, scored {src['scored']}) -> {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["recover", "score", "build"])
    ap.add_argument("--strata", default="hard_negative,ladder_only", help="series groups to complete (policy_pair, hard_negative, ladder_only)")
    ap.add_argument("--max-calls", type=int, default=4, help="max new 27B calls per series"); ap.add_argument("--threads", type=int, default=4, help="parallel 27B requests (the 27B fits 4 slots on the 16 GB GPU)")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--accept", type=float, default=.2); ap.add_argument("--reject", type=float, default=.2)
    a = ap.parse_args(); {"recover": recover, "score": score, "build": build}[a.cmd](a)
