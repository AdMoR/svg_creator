import mlflow, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mlflow.tracking import MlflowClient
mlflow.set_tracking_uri("http://127.0.0.1:5000"); c=MlflowClient()
ex=c.get_experiment_by_name("svg_drawer/p4b_sft")
runs={r.info.run_name:r for r in c.search_runs([ex.experiment_id])}
fig,ax=plt.subplots(1,2,figsize=(13,4.5))
for n,lab in [("sft_cs_1000","SFT 1k"),("sft_cs_5000","SFT 5k"),("sft_cs_10000","SFT 10k")]:
    if n not in runs: print("missing",n); continue
    rid=runs[n].info.run_id
    tl=c.get_metric_history(rid,"train_loss"); vl=c.get_metric_history(rid,"val_loss")
    y=np.array([m.value for m in tl]); x=np.arange(len(y))/len(y)
    k=20; ys=np.convolve(y,np.ones(k)/k,"valid")
    ax[0].plot(x[k-1:],ys,label=f"{lab} ({len(y)} steps)")
    ax[1].plot(range(len(vl)),[m.value for m in vl],"o-",label=lab)
    print(lab,"train first/last(avg20)",ys[0],ys[-1],"val",[round(m.value,4) for m in vl])
ax[0].set(title="SFT train loss (20-step moving avg)",xlabel="fraction of training",ylabel="CE on SVG tokens");ax[1].set(title="SFT val loss (200 held-out)",xlabel="epoch (0 = before training)",ylabel="val loss")
for a in ax: a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("data/hr/plots/sft_loss.png",dpi=90)
