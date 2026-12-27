"""Can the judge verify a free-form 'this is X' claim? Real clean ColorSVG icons (not judge-training images):
 true claim = its own subject / caption, false claim = another icon's subject / caption (random pairing).
 usage: judge_freeform_test.py <judge_dir>..."""
import re, sys, random
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from svg_drawer.common.config import load_config
from svg_drawer.judge.pointwise.infer import Judge

def subject(c):
    m = re.match(r"\s*((?:a|an|the|two|three|four)\s+.+?)(?=\s+(?:with|on|in|inside|beneath|wearing|angled|sitting|lying|crossing|and|showing|pointing|set|against|holding|standing|being|having|featuring|over|under|next|beside|above|below|from|made)\b|[,.;]|$)", c, re.I)
    return m.group(1).strip() if m and len(m.group(1).split()) >= 2 else None


def main():
    fp = pd.read_parquet("data/p3/v5/fp_clean_set.parquet"); cap = pd.read_parquet("data/sft_cs/subagent38k.parquet").set_index("seed_id").description
    df = fp[fp.seed_id.isin(cap.index)].sample(600, random_state=0).reset_index(drop=True); df["cap"] = cap.loc[df.seed_id].values; df["subj"] = df.cap.map(subject)
    ok = df[df.subj.notna()].reset_index(drop=True); print(f"{len(df)} icons, {len(ok)} with an extractable subject; examples:", ok.subj.head(6).tolist())
    rng = random.Random(0); perm = [(i + rng.randint(1, len(ok) - 1)) % len(ok) for i in range(len(ok))]
    J_cfg = load_config()["judge"]["model"]; res = {}
    for d in sys.argv[1:]:
        J = Judge(J_cfg, adapter=d, batch_size=16); tau = float((Path(d) / "tau.txt").read_text()); pngs = [open(p, "rb").read() for p in ok.image_path]
        for tag, f in (("subject  'This is {X}.'", lambda t: f"This is {t}."), ("caption  'The image shows: {caption}'", None)):
            t_true = ok.subj.tolist() if f else ok.cap.tolist(); t_false = [t_true[j] for j in perm]
            mk = f if f else (lambda t: f"The image shows: {t}")
            pt = np.asarray(J.p_yes(pngs, [mk(t) for t in t_true])); pf = np.asarray(J.p_yes(pngs, [mk(t) for t in t_false]))
            y = np.r_[np.ones(len(pt)), np.zeros(len(pf))]; p = np.r_[pt, pf]
            print(f"{Path(d).name} | {tag}: AUC {roc_auc_score(y, p):.3f} | at tau {tau:.2f}: true-claim yes {np.mean(pt > tau):.3f}, false-claim yes {np.mean(pf > tau):.3f}")
            res[(Path(d).name, tag)] = (pt, pf)
        del J; import torch; torch.cuda.empty_cache()
    best = res[(Path(sys.argv[-1]).name, "subject  'This is {X}.'")]; ok = ok.assign(p_true=best[0], p_false=best[1], wrong_subj=[ok.subj[j] for j in perm])
    ok.to_parquet("data/hr/freeform_test.parquet")
    print("\nworst misses (true claim rejected):"); print(ok.nsmallest(8, "p_true")[["seed_id", "subj", "p_true"]].to_string())
    print("\nworst false accepts:"); print(ok.nlargest(8, "p_false")[["seed_id", "subj", "wrong_subj", "p_false"]].to_string())

if __name__ == "__main__":
    main()
