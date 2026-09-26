"""Preregistered follow-up experiments on the immutable NWPU feature cache.

Run one stage at a time. Artifacts are resumable and carry a provenance hash;
completed or failed runs are never silently replaced.
"""
import argparse
import json
import math
import time
import traceback
from pathlib import Path

import geoopt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .common import ROOT, config, device_name, fingerprint, read_json, seed_all, sync, write_json
from .experiment import embeddings, predict
from .features import load_cache
from .geometry import clip_tangent, poincare_pairwise
from .metrics import classification_metrics, exact_neighbors, load_taxonomy, retrieval_metrics


OUT = ROOT / "results/extensions"
RUNS = ROOT / "runs/extensions"
FIG = ROOT / "figures/extensions"
SEEDS = [0, 1, 2]
EPOCHS = 30
DIM = 128


class ExtendedHead(nn.Module):
    """One parameterization; only point map and similarity change."""
    def __init__(self, input_dim, dim, classes, geometry, curvature=.1, clip_norm=1., coarse_classes=0):
        super().__init__()
        self.geometry = geometry
        self.clip_norm = float(clip_norm)
        self.register_buffer("fixed_c", torch.tensor(float(curvature)))
        self.projection = nn.Linear(input_dim, dim)
        self.prototypes = nn.Parameter(torch.randn(classes, dim) * .02)
        self.coarse_prototypes = nn.Parameter(torch.randn(coarse_classes, dim) * .02) if coarse_classes else None

    @property
    def c(self):
        return self.fixed_c

    def _points(self, x):
        if self.geometry == "cosine":
            return F.normalize(x, dim=-1), x.new_tensor(0.)
        x, fraction = clip_tangent(x, self.clip_norm)
        if self.geometry == "flat":
            return x, fraction
        if self.geometry == "hyperbolic":
            return geoopt.manifolds.stereographic.math.expmap0(x, k=-self.c), fraction
        raise ValueError(self.geometry)

    def embed(self, x):
        return self._points(self.projection(x))

    def prototype_points(self, coarse=False):
        p = self.coarse_prototypes if coarse else self.prototypes
        return self._points(p)[0]

    def similarity(self, x, y):
        if self.geometry == "cosine":
            return x @ y.T
        if self.geometry == "flat":
            return -2 * torch.cdist(x, y)
        return -poincare_pairwise(x, y, self.c)

    def radius(self, x):
        if self.geometry == "hyperbolic":
            return geoopt.manifolds.stereographic.math.dist0(x, k=-self.c)
        return x.norm(dim=-1)

    def forward(self, x):
        z, fraction = self.embed(x)
        return self.similarity(z, self.prototype_points()), fraction

    def coarse_logits(self, x):
        if self.coarse_prototypes is None:
            raise RuntimeError("No coarse prototype bank")
        z, _ = self.embed(x)
        return self.similarity(z, self.prototype_points(coarse=True))


def summarize(frame, group):
    metrics = [c for c in frame.select_dtypes(include=[np.number]).columns if c not in {"seed"}]
    rows = []
    for key, g in frame.groupby(group, dropna=False, sort=True):
        if not isinstance(key, tuple): key = (key,)
        base = dict(zip(group, key))
        for metric in metrics:
            values = g[metric].dropna()
            rows.append({**base, "metric": metric, "n": len(values), "mean": values.mean() if len(values) else np.nan,
                         "std": values.std(ddof=1) if len(values)>1 else np.nan})
    return pd.DataFrame(rows)


def load_data():
    cfg = config()
    x, index, meta = load_cache()
    classes = index.sort_values("label").drop_duplicates("label").class_name.tolist()
    taxonomy = load_taxonomy(ROOT/"configs/nwpu_taxonomy.json", classes, allow_provisional=True)
    ids = {s:index.loc[index.split.eq(s),"row"].to_numpy() for s in ["train","val","test"]}
    device = device_name()
    data = {s:torch.from_numpy(np.array(x[rows])).to(device) for s,rows in ids.items()}
    label_series = index.set_index("row").label
    labels = {s:torch.tensor(label_series.loc[rows].to_numpy(),device=device) for s,rows in ids.items()}
    coarse_names = sorted({p[0] for p in taxonomy.paths})
    coarse_map = {name:i for i,name in enumerate(coarse_names)}
    leaf_to_coarse = torch.tensor([coarse_map[p[0]] for p in taxonomy.paths],device=device)
    coarse = {s:leaf_to_coarse[labels[s]] for s in labels}
    return cfg, data, labels, coarse, ids, classes, coarse_names, taxonomy, meta, index


def key_name(spec):
    pieces = [spec["geometry"], f"d{spec.get('dim',DIM)}", f"c{spec.get('curvature',0)}", f"r{spec.get('clip_norm',0)}",
              f"s{spec['seed']}"]
    if spec.get("joint"): pieces.append("joint")
    if "shot" in spec: pieces.append(f"n{spec['shot']}")
    if "imbalance" in spec: pieces.append(f"ir{spec['imbalance']}")
    return "_".join(map(str,pieces)).replace(".","p")


def subset_rows(labels, count, rng_seed=2026):
    y = labels.cpu().numpy()
    rng = np.random.default_rng(rng_seed)
    chosen = []
    for cls in np.unique(y):
        rows = np.flatnonzero(y == cls)
        chosen.extend(rng.permutation(rows)[:int(count)].tolist())
    return np.asarray(sorted(chosen))


def longtail_rows(labels, ratio, rng_seed=2026):
    y = labels.cpu().numpy(); rng = np.random.default_rng(rng_seed)
    classes = rng.permutation(np.unique(y))
    counts = np.rint(420 * ratio ** (-np.arange(len(classes))/(len(classes)-1))).astype(int)
    chosen, assigned = [], {}
    for cls, count in zip(classes, counts):
        rows = np.flatnonzero(y == cls)
        take = rng.permutation(rows)[:count]
        chosen.extend(take.tolist()); assigned[int(cls)] = int(count)
    return np.asarray(sorted(chosen)), assigned


def train_one(spec, data, labels, coarse, train_position, folder, identity):
    folder.mkdir(parents=True,exist_ok=True)
    provenance = fingerprint({"spec":spec,"identity":identity,"epochs":EPOCHS,"implementation":Path(__file__).read_text()})
    status_path = folder/"status.json"
    if status_path.exists():
        old = read_json(status_path)
        if old["provenance"] != provenance: raise ValueError(f"Incompatible existing run: {folder}")
        if old["status"] in {"complete","failed"}: return old
    seed_all(spec["seed"])
    device=data["train"].device
    head=ExtendedHead(data["train"].shape[1],spec.get("dim",DIM),45,spec["geometry"],spec.get("curvature",.1),
                      spec.get("clip_norm",1.),11 if spec.get("joint") else 0).to(device)
    optimizer=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=0.)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=EPOCHS)
    generator=torch.Generator().manual_seed(spec["seed"])
    rows=[]; start=time.perf_counter()
    try:
        for epoch in range(EPOCHS):
            head.train(); sync(device); tick=time.perf_counter()
            order=train_position[torch.randperm(len(train_position),generator=generator)]
            loss_sum=clip_sum=0.
            for batch in order.split(512):
                optimizer.zero_grad(set_to_none=True)
                logits, fraction=head(data["train"][batch])
                loss=F.cross_entropy(logits,labels["train"][batch])
                if spec.get("joint"):
                    loss=loss + .5*F.cross_entropy(head.coarse_logits(data["train"][batch]),coarse["train"][batch])
                if not torch.isfinite(loss): raise FloatingPointError("nonfinite loss")
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in head.parameters()):
                    raise FloatingPointError("nonfinite gradient")
                optimizer.step(); loss_sum += float(loss.detach())*len(batch); clip_sum += float(fraction)*len(batch)
            scheduler.step(); sync(device); seconds=time.perf_counter()-tick
            head.eval(); prediction,val_clip=predict(head,data["val"])
            row={"epoch":epoch+1,"loss":loss_sum/len(order),"train_clip_fraction":clip_sum/len(order),
                 "val_clip_fraction":val_clip,"val_top1":float(np.mean(prediction==labels["val"].cpu().numpy())),"seconds":seconds}
            if spec.get("joint"):
                with torch.no_grad():
                    cp=torch.cat([head.coarse_logits(b).argmax(1).cpu() for b in data["val"].split(512)]).numpy()
                row["val_direct_coarse_accuracy"]=float(np.mean(cp==coarse["val"].cpu().numpy()))
            rows.append(row); pd.DataFrame(rows).to_csv(folder/"epochs.csv",index=False)
        torch.save({"state_dict":head.cpu().state_dict(),"spec":spec,"provenance":provenance},folder/"head.pt")
        result={"status":"complete","provenance":provenance,"val_top1":rows[-1]["val_top1"],
                "mean_epoch_seconds":float(np.mean([r["seconds"] for r in rows])),
                "train_clip_fraction":rows[-1]["train_clip_fraction"],"val_clip_fraction":rows[-1]["val_clip_fraction"],
                "total_seconds":time.perf_counter()-start,"error":None}
        if spec.get("joint"): result["val_direct_coarse_accuracy"]=rows[-1]["val_direct_coarse_accuracy"]
    except Exception as exc:
        result={"status":"failed","provenance":provenance,"total_seconds":time.perf_counter()-start,
                "error":f"{type(exc).__name__}: {exc}"}
        (folder/"failure.txt").write_text(traceback.format_exc())
    write_json(status_path,result); return result


def load_head(spec, data, path):
    h=ExtendedHead(data["train"].shape[1],spec.get("dim",DIM),45,spec["geometry"],spec.get("curvature",.1),
                   spec.get("clip_norm",1.),11 if spec.get("joint") else 0).to(data["train"].device)
    h.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["state_dict"]); h.eval(); return h


def evaluate(spec, head, data, labels, coarse, ids, classes, taxonomy, train_position=None, extra=None):
    train_position=np.arange(len(data["train"])) if train_position is None else np.asarray(train_position)
    pred,clip=predict(head,data["test"]); truth=labels["test"].cpu().numpy()
    out={**spec,"test_clip_fraction":clip,**classification_metrics(truth,pred,taxonomy)}
    if spec.get("joint"):
        with torch.no_grad():
            cp=torch.cat([head.coarse_logits(b).argmax(1).cpu() for b in data["test"].split(512)]).numpy()
        out["direct_coarse_accuracy"]=float(np.mean(cp==coarse["test"].cpu().numpy()))
    with torch.no_grad():
        q=embeddings(head,data["test"]); g=embeddings(head,data["train"][torch.as_tensor(train_position,device=data["train"].device)])
        neighbors=exact_neighbors(head,q,g,10)
    gallery_labels=labels["train"][torch.as_tensor(train_position,device=labels["train"].device)].cpu().numpy()
    out.update(retrieval_metrics(truth,gallery_labels,neighbors,[1,5,10],taxonomy))
    if extra and "class_counts" in extra:
        correct=(pred==truth); counts=extra["class_counts"]
        ordered=np.array([counts[i] for i in range(45)])
        order=np.argsort(ordered); groups=np.empty(45,dtype=int)
        groups[order[:15]]=0; groups[order[15:30]]=1; groups[order[30:]]=2
        for name,code in [("few",0),("medium",1),("many",2)]: out[f"{name}_accuracy"]=float(correct[groups[truth]==code].mean())
        per=[]
        for c in range(45): per.append({**spec,"class_name":classes[c],"train_count":counts[c],"accuracy":float(correct[truth==c].mean())})
        extra["per_class"].extend(per)
        out["macro_accuracy"]=float(np.mean([correct[truth==c].mean() for c in range(45)]))
    return out


def protocol(stage, meta, more=None):
    value={"stage":stage,"cache_index_hash":meta["index_hash"],"cache_reused":True,"epochs":EPOCHS,"seeds":SEEDS,
           "dimension":DIM,"selection":"mean final-epoch validation top-1 over three seeds; test evaluated after selection",
           "taxonomy":"Li et al. (2022) Table 1; published author-defined, provisional pending human verification",
           "negative_results_retained":True}
    value.update(more or {}); return value


def run_hierarchy(bundle):
    cfg,data,labels,coarse,ids,classes,coarse_names,taxonomy,meta,index=bundle
    out=OUT/"01_hierarchy"; out.mkdir(parents=True,exist_ok=True)
    # Re-score the already selected leaf-only matched checkpoints without retraining.
    from .experiment import build_head
    leaf=[]
    for geometry,curvature in [("euclidean",1.),("hyperbolic",.1)]:
        for seed in SEEDS:
            spec={"geometry":geometry,"dim":128,"curvature":curvature,"learnable":False,"seed":seed}
            h=build_head(spec,cfg,768,45).to(data["train"].device)
            artifact=torch.load(ROOT/"runs/full"/f"{geometry}_d128_c{curvature}_s{seed}"/"head.pt",map_location="cpu",weights_only=True)
            h.load_state_dict(artifact["state_dict"]); h.eval()
            row=evaluate({"geometry":geometry,"seed":seed,"training":"leaf_only"},h,data,labels,coarse,ids,classes,taxonomy)
            leaf.append(row); print("hierarchy leaf-only",geometry,seed,row["top1"],flush=True)
    pd.DataFrame(leaf).to_csv(out/"leaf_only_by_seed.csv",index=False)
    summarize(pd.DataFrame(leaf),["geometry","training"]).to_csv(out/"leaf_only_summary.csv",index=False)
    joint=[]; allpos=torch.arange(len(data["train"]))
    identity=protocol("hierarchy",meta,{"loss":"leaf CE + 0.5 coarse CE"})
    for geometry,curvature in [("cosine",.1),("hyperbolic",.1)]:
        for seed in SEEDS:
            spec={"geometry":geometry,"curvature":curvature,"clip_norm":1.,"dim":DIM,"seed":seed,"joint":True}
            folder=RUNS/"01_hierarchy"/key_name(spec); status=train_one(spec,data,labels,coarse,allpos,folder,identity)
            row={**spec,**status}
            if status["status"]=="complete": row.update(evaluate(spec,load_head(spec,data,folder/"head.pt"),data,labels,coarse,ids,classes,taxonomy))
            joint.append(row); pd.DataFrame(joint).to_csv(out/"joint_by_seed.csv",index=False)
            print("hierarchy joint",geometry,seed,status["status"],row.get("top1"),flush=True)
    summarize(pd.DataFrame(joint),["geometry"]).to_csv(out/"joint_summary.csv",index=False)
    write_json(out/"protocol.json",identity)


def run_lowshot(bundle):
    cfg,data,labels,coarse,ids,classes,coarse_names,taxonomy,meta,index=bundle
    out=OUT/"02_lowshot"; out.mkdir(parents=True,exist_ok=True); rows=[]
    identity=protocol("lowshot",meta,{"shots_per_class":[4,21,42,105],"subset_seed":2026,"nested":True})
    for shot in [4,21,42,105]:
        pos=subset_rows(labels["train"],shot)
        for geometry in ["cosine","hyperbolic"]:
            for seed in SEEDS:
                spec={"geometry":geometry,"curvature":.1,"clip_norm":1.,"dim":DIM,"seed":seed,"shot":shot}
                folder=RUNS/"02_lowshot"/key_name(spec); status=train_one(spec,data,labels,coarse,torch.as_tensor(pos),folder,identity)
                row={**spec,**status}
                if status["status"]=="complete": row.update(evaluate(spec,load_head(spec,data,folder/"head.pt"),data,labels,coarse,ids,classes,taxonomy,pos))
                rows.append(row); pd.DataFrame(rows).to_csv(out/"by_seed.csv",index=False)
                print("lowshot",shot,geometry,seed,status["status"],row.get("top1"),flush=True)
    frame=pd.DataFrame(rows); summarize(frame,["shot","geometry"]).to_csv(out/"summary.csv",index=False)
    write_json(out/"protocol.json",identity)


def run_ablation(bundle):
    cfg,data,labels,coarse,ids,classes,coarse_names,taxonomy,meta,index=bundle
    out=OUT/"03_ablation"; out.mkdir(parents=True,exist_ok=True); rows=[]; pos=torch.arange(len(data["train"]))
    identity=protocol("ablation",meta,{"curvatures":[.01,.03,.1,.3,1.],"clip_radii":[.25,.5,1.,2.,4.],
        "flat_control":"clip(z,r), clip(p,r), similarity=-2 Euclidean distance"})
    specs=[]
    for c in [.01,.03,.1,.3,1.]:
        for radius in [.25,.5,1.,2.,4.]:
            for seed in SEEDS: specs.append({"geometry":"hyperbolic","curvature":c,"clip_norm":radius,"dim":DIM,"seed":seed})
    for radius in [.25,.5,1.,2.,4.]:
        for seed in SEEDS: specs.append({"geometry":"flat","curvature":0.,"clip_norm":radius,"dim":DIM,"seed":seed})
    for spec in specs:
        folder=RUNS/"03_ablation"/key_name(spec); status=train_one(spec,data,labels,coarse,pos,folder,identity)
        rows.append({**spec,**status}); pd.DataFrame(rows).to_csv(out/"validation_by_seed.csv",index=False)
        print("ablation",key_name(spec),status["status"],status.get("val_top1"),flush=True)
    frame=pd.DataFrame(rows); summary=summarize(frame,["geometry","curvature","clip_norm"]); summary.to_csv(out/"validation_summary_long.csv",index=False)
    eligible=frame[frame.status.eq("complete")].groupby(["geometry","curvature","clip_norm"]).agg(n=("seed","size"),val_top1_mean=("val_top1","mean"),val_top1_std=("val_top1","std")).reset_index()
    eligible=eligible[eligible.n.eq(3)]
    selected=eligible.sort_values(["geometry","val_top1_mean","curvature","clip_norm"],ascending=[True,False,True,True]).groupby("geometry").head(1)
    selected.to_csv(out/"selected.csv",index=False); tests=[]
    for setting in selected.to_dict("records"):
        for seed in SEEDS:
            spec={"geometry":setting["geometry"],"curvature":float(setting["curvature"]),"clip_norm":float(setting["clip_norm"]),"dim":DIM,"seed":seed}
            folder=RUNS/"03_ablation"/key_name(spec)
            tests.append(evaluate(spec,load_head(spec,data,folder/"head.pt"),data,labels,coarse,ids,classes,taxonomy))
            pd.DataFrame(tests).to_csv(out/"selected_test_by_seed.csv",index=False)
    summarize(pd.DataFrame(tests),["geometry","curvature","clip_norm"]).to_csv(out/"selected_test_summary.csv",index=False)
    write_json(out/"protocol.json",identity)


def selected_controls():
    selected=pd.read_csv(OUT/"03_ablation/selected.csv")
    return {r.geometry:(float(r.curvature),float(r.clip_norm)) for r in selected.itertuples()}


def run_longtail(bundle):
    cfg,data,labels,coarse,ids,classes,coarse_names,taxonomy,meta,index=bundle
    out=OUT/"04_longtail"; out.mkdir(parents=True,exist_ok=True); rows=[]; per=[]; controls=selected_controls()
    settings=[("cosine",.1,1.)]+[(g,*controls[g]) for g in ["flat","hyperbolic"]]
    identity=protocol("longtail",meta,{"imbalance_ratios":[10,50],"maximum_per_class":420,"frequency_order_seed":2026,
        "settings":{"cosine":[.1,1.],**{g:list(controls[g]) for g in controls}}})
    for ratio in [10,50]:
        pos,counts=longtail_rows(labels["train"],ratio)
        pd.DataFrame({"class_name":classes,"label":range(45),"train_count":[counts[i] for i in range(45)]}).to_csv(out/f"counts_ir{ratio}.csv",index=False)
        for geometry,c,radius in settings:
            for seed in SEEDS:
                spec={"geometry":geometry,"curvature":c,"clip_norm":radius,"dim":DIM,"seed":seed,"imbalance":ratio}
                folder=RUNS/"04_longtail"/key_name(spec); status=train_one(spec,data,labels,coarse,torch.as_tensor(pos),folder,identity)
                row={**spec,**status}
                if status["status"]=="complete": row.update(evaluate(spec,load_head(spec,data,folder/"head.pt"),data,labels,coarse,ids,classes,taxonomy,pos,{"class_counts":counts,"per_class":per}))
                rows.append(row); pd.DataFrame(rows).to_csv(out/"by_seed.csv",index=False); pd.DataFrame(per).to_csv(out/"per_class.csv",index=False)
                print("longtail",ratio,geometry,seed,status["status"],row.get("top1"),flush=True)
    summarize(pd.DataFrame(rows),["imbalance","geometry"]).to_csv(out/"summary.csv",index=False); write_json(out/"protocol.json",identity)


def tree_data(branching=3, depth=5):
    parent=[-1]; level=[0]
    frontier=[0]
    for d in range(1,depth+1):
        nxt=[]
        for p in frontier:
            for _ in range(branching): parent.append(p); level.append(d); nxt.append(len(parent)-1)
        frontier=nxt
    n=len(parent); paths=[]
    for i in range(n):
        path=[]; j=i
        while j!=-1: path.append(j); j=parent[j]
        paths.append(path[::-1])
    dist=np.zeros((n,n),dtype=np.float32)
    for i in range(n):
        for j in range(n):
            common=0
            for a,b in zip(paths[i],paths[j]):
                if a!=b: break
                common+=1
            dist[i,j]=len(paths[i])+len(paths[j])-2*common
    return np.array(parent),np.array(level),paths,dist


def run_synthetic(bundle):
    *_,meta,index=bundle; out=OUT/"05_synthetic"; out.mkdir(parents=True,exist_ok=True)
    parent,level,paths,target=tree_data(); n=len(parent); pairs=np.array([(i,j) for i in range(n) for j in range(i+1,n)])
    rng=np.random.default_rng(2026); pairs=rng.permutation(pairs); cut=int(.8*len(pairs)); train_pairs,test_pairs=pairs[:cut],pairs[cut:]
    device=device_name(); rows=[]
    for geometry in ["flat","hyperbolic"]:
        for seed in SEEDS:
            seed_all(seed); raw=nn.Parameter(torch.randn(n,16,device=device)*.01); opt=torch.optim.Adam([raw],lr=.03)
            start=time.perf_counter()
            for step in range(2000):
                opt.zero_grad(); z,_=clip_tangent(raw,4.)
                if geometry=="hyperbolic": z=geoopt.manifolds.stereographic.math.expmap0(z,k=torch.tensor(-.1,device=device))
                p=torch.as_tensor(train_pairs,device=device)
                pred=(2*torch.linalg.vector_norm(z[p[:,0]]-z[p[:,1]],dim=1) if geometry=="flat" else
                      geoopt.manifolds.stereographic.math.dist(z[p[:,0]],z[p[:,1]],k=torch.tensor(-.1,device=device)))
                truth=torch.as_tensor(target[train_pairs[:,0],train_pairs[:,1]],device=device)
                loss=F.mse_loss(pred/truth.mean(),truth/truth.mean()); loss.backward(); opt.step()
            with torch.no_grad():
                z,_=clip_tangent(raw,4.)
                if geometry=="hyperbolic": z=geoopt.manifolds.stereographic.math.expmap0(z,k=torch.tensor(-.1,device=device))
                p=torch.as_tensor(test_pairs,device=device)
                pred=(2*torch.linalg.vector_norm(z[p[:,0]]-z[p[:,1]],dim=1) if geometry=="flat" else
                      geoopt.manifolds.stereographic.math.dist(z[p[:,0]],z[p[:,1]],k=torch.tensor(-.1,device=device))).cpu().numpy()
            truth=target[test_pairs[:,0],test_pairs[:,1]]
            stress=float(np.sqrt(np.sum((pred-truth)**2)/np.sum(truth**2)))
            spearman=float(pd.Series(pred).rank().corr(pd.Series(truth).rank()))
            # Leaf-to-leaf retrieval: the closest relevant items are siblings under
            # the same immediate parent. Internal nodes are excluded because their
            # nearest tree neighbor is normally a parent or child, not a sibling.
            with torch.no_grad():
                if geometry=="flat": matrix=torch.cdist(z,z)*2
                else: matrix=-poincare_pairwise(z,z,torch.tensor(.1,device=z.device))
                score=-matrix if geometry=="flat" else matrix
                leaves=np.flatnonzero(level==level.max())
                leaf_score=score[torch.as_tensor(leaves,device=z.device)][:,torch.as_tensor(leaves,device=z.device)]
                leaf_score.fill_diagonal_(-torch.inf)
                nearest=leaves[leaf_score.argmax(1).cpu().numpy()]
            pp=float(np.mean(parent[nearest]==parent[leaves]))
            row={"geometry":geometry,"seed":seed,"nodes":n,"dimension":16,"train_pairs":len(train_pairs),"test_pairs":len(test_pairs),
                 "stress":stress,"spearman":spearman,"parent_precision_at_1":pp,"seconds":time.perf_counter()-start}
            rows.append(row); pd.DataFrame(rows).to_csv(out/"by_seed.csv",index=False); print("synthetic",geometry,seed,stress,spearman,pp,flush=True)
    summarize(pd.DataFrame(rows),["geometry"]).to_csv(out/"summary.csv",index=False)
    write_json(out/"protocol.json",{"constructed_mechanism_test":True,"branching":3,"depth":5,"nodes":n,"dimension":16,"steps":2000,
        "curvature":.1,"clip_radius":4.,"pair_split_seed":2026,"train_pair_fraction":.8,"seeds":SEEDS})


def make_figures():
    FIG.mkdir(parents=True,exist_ok=True)
    def plot(path,x,hue,metric,name,xlabel):
        frame=pd.read_csv(path); fig,ax=plt.subplots(figsize=(6.4,4.2))
        for key,g in frame.groupby(hue):
            s=g[g.metric.eq(metric)].sort_values(x); ax.errorbar(s[x],s["mean"],yerr=s["std"],marker="o",label=key)
        ax.set(xlabel=xlabel,ylabel=metric); ax.legend(); fig.tight_layout(); fig.savefig(FIG/name); plt.close(fig)
    plot(OUT/"02_lowshot/summary.csv","shot","geometry","top1","lowshot_top1.pdf","training images per class")
    plot(OUT/"04_longtail/summary.csv","imbalance","geometry","top1","longtail_top1.pdf","imbalance ratio")
    frame=pd.read_csv(OUT/"03_ablation/validation_by_seed.csv"); h=frame[frame.geometry.eq("hyperbolic")]
    pivot=h.groupby(["curvature","clip_norm"]).val_top1.mean().unstack(); fig,ax=plt.subplots(figsize=(6.4,4.2)); im=ax.imshow(pivot.values,aspect="auto")
    ax.set_xticks(range(len(pivot.columns)),pivot.columns); ax.set_yticks(range(len(pivot.index)),pivot.index); ax.set(xlabel="clip radius",ylabel="curvature")
    fig.colorbar(im,ax=ax,label="validation top-1"); fig.tight_layout(); fig.savefig(FIG/"curvature_clipping_validation.pdf"); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("stage",choices=["hierarchy","lowshot","ablation","longtail","synthetic","figures"]); args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True); RUNS.mkdir(parents=True,exist_ok=True)
    if args.stage=="figures": make_figures(); return
    bundle=load_data()
    {"hierarchy":run_hierarchy,"lowshot":run_lowshot,"ablation":run_ablation,"longtail":run_longtail,"synthetic":run_synthetic}[args.stage](bundle)


if __name__=="__main__": main()
