"""Resumable parallel range downloader: pdl.py URL OUT [segments]"""
import sys, os, urllib.request, threading, json
url, out = sys.argv[1], sys.argv[2]; nseg = int(sys.argv[3]) if len(sys.argv) > 3 else 12
req = urllib.request.Request(url, method="HEAD"); r = urllib.request.urlopen(req); size = int(r.headers["Content-Length"])
CH = 64 * 1024 * 1024; n = (size + CH - 1) // CH
state = out + ".state"; done = set(json.load(open(state))) if os.path.exists(state) else set()
if not os.path.exists(out):
    with open(out, "wb") as f: f.truncate(size)
lock = threading.Lock(); todo = [i for i in range(n) if i not in done]
def worker():
    while True:
        with lock:
            if not todo: return
            i = todo.pop(0)
        a, b = i * CH, min(size, (i + 1) * CH) - 1
        for attempt in range(8):
            try:
                rq = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
                data = urllib.request.urlopen(rq, timeout=60).read()
                if len(data) != b - a + 1: raise IOError("short")
                with lock:
                    with open(out, "r+b") as f: f.seek(a); f.write(data)
                    done.add(i); json.dump(sorted(done), open(state, "w"))
                    print(f"{len(done)}/{n}", flush=True)
                break
            except Exception as e: print("retry", i, e, flush=True)
ts = [threading.Thread(target=worker) for _ in range(nseg)]
[t.start() for t in ts]; [t.join() for t in ts]
assert len(done) == n; os.remove(state); print("DONE", out)
