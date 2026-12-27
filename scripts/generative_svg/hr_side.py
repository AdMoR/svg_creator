import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.image as mi, textwrap, os
E="data/hr/eval/"; ds=pd.read_parquet("data/hr/dataset.parquet")
def load(n):
    d=pd.read_parquet(E+n+"/scored.parquet"); d["row"]=range(len(d)); return d
b,s,r=load("base_T0.7"),load("sft_5000_T0.7"),load("reference")
b=b[(b.k==0)&(b.split=="test")]; s=s.set_index(["seed_id","k"])
r=r.drop_duplicates("seed_id").set_index("seed_id")
rows=b.sample(8,random_state=1)
fig,ax=plt.subplots(len(rows),3,figsize=(10,3.4*len(rows)))
def show(a,path,t):
    a.axis("off")
    if os.path.exists(path): a.imshow(mi.imread(path))
    else: a.text(.5,.5,"not rendered\n(invalid SVG)",ha="center",va="center")
    a.set_title(t,fontsize=8)
for i,(_,x) in enumerate(rows.iterrows()):
    y=s.loc[(x.seed_id,0)]; ins=ds.set_index("seed_id").loc[x.seed_id,"instruction"]
    show(ax[i,0],E+f"reference/renders/{r.loc[x.seed_id,'row']}.png","reference: "+textwrap.fill(ins,55)[:150])
    show(ax[i,1],E+f"base_T0.7/renders/{x.row}.png",f"BASE score {x.score:.2f} {x.svg_chars}ch"+(" TRUNC" if x.truncated else ""))
    show(ax[i,2],E+f"sft_5000_T0.7/renders/{y.row}.png",f"SFT-5k score {y.score:.2f} {y.svg_chars}ch"+(" TRUNC" if y.truncated else ""))
plt.tight_layout(); plt.savefig("data/hr/plots/side_by_side.png",dpi=80)
print(rows.score.mean(), [s.loc[(i,0)].score for i in rows.seed_id])
