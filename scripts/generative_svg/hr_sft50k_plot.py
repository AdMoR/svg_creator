"""Loss curves of the 50k SFT: stopped run + resumed run (both MLflow runs named sft_cs_50k) -> data/hr/plots/sft50k_loss.png"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, mlflow, numpy as np, pandas as pd

mlflow.set_tracking_uri("http://127.0.0.1:5000"); c = mlflow.tracking.MlflowClient()
e = c.get_experiment_by_name("svg_drawer/p4b_sft")
runs = sorted(c.search_runs([e.experiment_id], filter_string="tags.mlflow.runName='sft_cs_50k'"), key=lambda r: r.info.start_time)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
for r, lab, col in zip(runs, ("first run", "resumed (cleaned data)"), ("#2a78d6", "#eb6834")):
    get = lambda k: [(m.step, m.value) for m in sorted(c.get_metric_history(r.info.run_id, k), key=lambda m: m.step)]
    t = pd.DataFrame(get("train_loss"), columns=["step", "v"]); v = get("val_loss")
    t["ma"] = t.v.rolling(200, min_periods=20).mean()   # 200 logged points = 1000 steps
    for ax in axes:
        ax.plot(t.step, t.ma, color=col, lw=1.8, label=f"train, {lab} (1000-step mean)")
        ax.plot(*zip(*v), "o--", color=col, ms=6, label=f"val, {lab}")
    axes[0].plot(t.step, t.v, color=col, lw=0.4, alpha=0.18)
    for s, x in v: axes[1].annotate(f"{x:.4f}", (s, x), textcoords="offset points", xytext=(4, 6 if lab == "first run" else -12), fontsize=8, color=col)
    print(lab, r.info.status, "last step", int(t.step.iloc[-1]), "val", [(s, round(x, 4)) for s, x in v])
    k = t.step // 1000
    print(t.groupby(k).v.agg(["mean", "size"]).tail(8).round(4).to_string())
axes[0].set_title("All steps"); axes[0].set_ylim(0, 0.65)
axes[1].set_title("Zoom"); axes[1].set_xlim(5500, None); axes[1].set_ylim(0.22, 0.32)
for ax in axes: ax.set_xlabel("optimizer step"); ax.set_ylabel("loss (SVG tokens)"); ax.grid(alpha=0.25)
axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig("data/hr/plots/sft50k_loss.png", dpi=130)
