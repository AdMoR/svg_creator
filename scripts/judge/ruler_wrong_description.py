"""Wrong-description check for the v2 judge: score every test image under its own description and under another drawing's description (instruction + rubric item).
If the judge reads the concept, the ranking within a series should degrade and P(yes) of the finished drawing should drop under the wrong description.
usage: ruler_wrong_description.py [--adapter DIR]"""
import sys, json, random, argparse
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]
import importlib
from ruler_train_pairjudge import Judge

T = None
def auc(pos, neg): return float(np.mean([(p > n) + .5 * (p == n) for p in pos for n in neg]))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--module", default="ruler_train_listwise2"); ap.add_argument("--dir", default="listwise_v2"); ap.add_argument("--run", default="wrong_description_check"); a = ap.parse_args(); T = importlib.import_module(a.module); a.adapter = str(ROOT / "data/ruler/pairjudge" / a.dir / "adapter")
    _, te = T.load(3); rng = random.Random(0); J = Judge("Qwen/Qwen3.5-0.8B", 32, 1000, "cuda"); J.model.eval()
    others = {}
    for s in te:
        c = [o for o in te if o["r"]["instruction"] != s["r"]["instruction"]]; others[s["pid"]] = rng.choice(c)["r"]
    res = {}
    for name in ("untrained", "trained"):
        if name == "trained":
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            set_peft_model_state_dict(J.model, load_file(a.adapter + "/adapter_model.safetensors"))
        Zr, Zw = [], []
        with torch.no_grad():
            for s in te:
                Zr.append(np.array([float(J.z(p, s["r"], 1)) for p in s["paths"]])); Zw.append(np.array([float(J.z(p, others[s["pid"]], 1)) for p in s["paths"]]))
        mr, mw = T.metrics(te, Zr), T.metrics(te, Zw); sg = lambda z: 1 / (1 + np.exp(-z))
        top_r = [sg(z[-1]) for z in Zr]; top_w = [sg(z[-1]) for z in Zw]
        res[name] = {"own": mr, "wrong": mw, "top_P_own": round(float(np.mean(top_r)), 3), "top_P_wrong": round(float(np.mean(top_w)), 3), "AUC_top_own_vs_wrong": round(auc(top_r, top_w), 3),
                     "AUC_all_images_own_vs_wrong": round(auc([sg(x) for z in Zr for x in z], [sg(x) for z in Zw for x in z]), 3),
                     "P_by_level_own": {str(l): round(float(np.mean([sg(z[s["lv"].index(l)]) for s, z in zip(te, Zr) if l in s["lv"]])), 3) for l in range(-4, 9)},
                     "P_by_level_wrong": {str(l): round(float(np.mean([sg(z[s["lv"].index(l)]) for s, z in zip(te, Zw) if l in s["lv"]])), 3) for l in range(-4, 9)}}
        print(name, json.dumps(res[name]), flush=True)
    json.dump(res, open(ROOT / "data/ruler/pairjudge" / a.dir / "wrong_description.json", "w"), indent=1)
    import mlflow; mlflow.set_tracking_uri("http://127.0.0.1:5000"); mlflow.set_experiment(T.EXPERIMENT); mlflow.start_run(run_name=a.run)
    for n, r in res.items():
        T.mlflow_metrics(mlflow, f"{n}_own", r["own"], 0); T.mlflow_metrics(mlflow, f"{n}_wrong", r["wrong"], 0); mlflow.log_metrics({f"{n}/top_P_own": r["top_P_own"], f"{n}/top_P_wrong": r["top_P_wrong"], f"{n}/AUC_top": r["AUC_top_own_vs_wrong"], f"{n}/AUC_all": r["AUC_all_images_own_vs_wrong"]})
    mlflow.log_dict(res, "wrong_description.json"); mlflow.end_run()
