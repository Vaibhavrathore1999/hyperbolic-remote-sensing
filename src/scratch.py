"""Train a small image encoder from scratch with matched prototype heads."""
import argparse
import math
import time
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .common import ROOT, config, device_name, fingerprint, read_json, seed_all, sync, write_json
from .extensions import ExtendedHead, longtail_rows, subset_rows, summarize
from .features import load_cache
from .metrics import classification_metrics, exact_neighbors, load_taxonomy, retrieval_metrics


OUT=ROOT/"results/scratch"
RUNS=ROOT/"runs/scratch"
FIG=ROOT/"figures/scratch"
SEEDS=[0,1,2]
EPOCHS=30
IMAGE_SIZE=64
BATCH=512
SETTINGS={"cosine":dict(curvature=.01,clip_norm=4.),
          "flat":dict(curvature=0.,clip_norm=4.),
          "hyperbolic":dict(curvature=.01,clip_norm=4.)}


class ImageRows(Dataset):
    def __init__(self,index,row_ids,transform):
        indexed=index.set_index("row")
        self.rows=np.asarray(row_ids,dtype=int)
        selected=indexed.loc[self.rows]
        self.paths=selected.path.tolist(); self.labels=selected.label.to_numpy(dtype=np.int64)
        self.transform=transform
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        with Image.open(self.paths[i]) as image:
            x=self.transform(image.convert("RGB"))
        return x,int(self.labels[i]),int(self.rows[i])


def transforms_for_training():
    mean=(.485,.456,.406); std=(.229,.224,.225)
    rotations=transforms.RandomChoice([transforms.RandomRotation((a,a)) for a in [0,90,180,270]])
    train=transforms.Compose([transforms.RandomResizedCrop(IMAGE_SIZE,scale=(.7,1.),ratio=(.9,1.1),antialias=True),
        transforms.RandomHorizontalFlip(),transforms.RandomVerticalFlip(),rotations,
        transforms.ToTensor(),transforms.Normalize(mean,std)])
    evaluation=transforms.Compose([transforms.Resize((IMAGE_SIZE,IMAGE_SIZE),antialias=True),
        transforms.ToTensor(),transforms.Normalize(mean,std)])
    return train,evaluation


class ConvEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        blocks=[]; incoming=3
        for outgoing in [16,32,64,128]:
            blocks += [nn.Conv2d(incoming,outgoing,3,padding=1,bias=False),nn.BatchNorm2d(outgoing),nn.ReLU(),nn.MaxPool2d(2)]
            incoming=outgoing
        self.blocks=nn.Sequential(*blocks); self.pool=nn.AdaptiveAvgPool2d(1)
    def forward(self,x): return self.pool(self.blocks(x)).flatten(1)


class ScratchModel(nn.Module):
    def __init__(self,geometry):
        super().__init__(); setting=SETTINGS[geometry]
        self.encoder=ConvEncoder()
        self.head=ExtendedHead(128,128,45,geometry,setting["curvature"],setting["clip_norm"])
        # softplus(raw)=1 at initialization; identical learnable scale for every geometry.
        self.raw_scale=nn.Parameter(torch.tensor(math.log(math.e-1.)))
    @property
    def geometry(self): return self.head.geometry
    @property
    def c(self): return self.head.c
    @property
    def logit_scale(self): return F.softplus(self.raw_scale)+1e-6
    def embed(self,x): return self.head.embed(self.encoder(x))
    def similarity(self,x,y): return self.head.similarity(x,y)
    def radius(self,x): return self.head.radius(x)
    def prototype_points(self): return self.head.prototype_points()
    def forward(self,x):
        logits,clip=self.head(self.encoder(x)); return logits*self.logit_scale,clip


def loaders(index,train_rows,val_rows,test_rows,seed,workers=4):
    train_tf,eval_tf=transforms_for_training(); pin=torch.cuda.is_available()
    generator=torch.Generator().manual_seed(seed)
    train=DataLoader(ImageRows(index,train_rows,train_tf),batch_size=BATCH,shuffle=True,num_workers=workers,
                     pin_memory=pin,generator=generator,persistent_workers=workers>0)
    def evaluation(rows,bs=BATCH):
        return DataLoader(ImageRows(index,rows,eval_tf),batch_size=bs,shuffle=False,num_workers=workers,pin_memory=pin,
                          persistent_workers=workers>0)
    return train,evaluation(val_rows),evaluation(test_rows),evaluation(train_rows)


@torch.no_grad()
def infer(model,loader,device,return_embeddings=False):
    model.eval(); ys=[]; preds=[]; rows=[]; zs=[]; clip_sum=radius_sum=boundary_sum=0.; count=0; boundary_max=0.
    for x,y,row in loader:
        x=x.to(device,non_blocking=True)
        features=model.encoder(x); z,clip=model.head.embed(features)
        logits=model.head.similarity(z,model.head.prototype_points())*model.logit_scale
        ys.append(y.numpy()); preds.append(logits.argmax(1).cpu().numpy()); rows.append(row.numpy())
        if return_embeddings: zs.append(z)
        n=len(x); count+=n; clip_sum+=float(clip)*n; radius_sum+=float(model.radius(z).sum())
        if model.geometry=="hyperbolic":
            utilization=z.norm(dim=1)*math.sqrt(float(model.c)); boundary_sum+=float(utilization.sum()); boundary_max=max(boundary_max,float(utilization.max()))
    result={"truth":np.concatenate(ys),"prediction":np.concatenate(preds),"rows":np.concatenate(rows),
            "clip_fraction":clip_sum/count,"mean_radius":radius_sum/count,
            "mean_boundary_utilization":boundary_sum/count if model.geometry=="hyperbolic" else np.nan,
            "max_boundary_utilization":boundary_max if model.geometry=="hyperbolic" else np.nan}
    if return_embeddings: result["embeddings"]=torch.cat(zs)
    return result


def condition_rows(condition,index):
    train_rows=index.loc[index.split.eq("train"),"row"].to_numpy()
    label_by_row=index.set_index("row").label
    labels=torch.tensor(label_by_row.loc[train_rows].to_numpy())
    if condition=="balanced": return train_rows,{int(c):420 for c in range(45)}
    if condition=="lowshot42":
        pos=subset_rows(labels,42); return train_rows[pos],{int(c):42 for c in range(45)}
    pos,counts=longtail_rows(labels,50); return train_rows[pos],counts


def run_name(geometry,seed): return f"{geometry}_s{seed}"


def identity(condition,meta):
    return {"condition":condition,"cache_index_hash":meta["index_hash"],"split_seed":config()["split_seed"],
        "epochs":EPOCHS,"image_size":IMAGE_SIZE,"batch_size":BATCH,"learning_rate":3e-4,"weight_decay":1e-4,
        "seeds":SEEDS,"settings":SETTINGS,"learnable_inverse_temperature":True,
        "implementation":fingerprint({"scratch":Path(__file__).read_text(),"geometry":(ROOT/"src/geometry.py").read_text(),
                                      "plan":(ROOT/"SCRATCH_EXPERIMENT_PLAN.md").read_text()})}


def train_one(condition,geometry,seed,index,rows,val_rows,test_rows,meta,workers):
    folder=RUNS/condition/run_name(geometry,seed); folder.mkdir(parents=True,exist_ok=True)
    ident=identity(condition,meta); provenance=fingerprint({"identity":ident,"geometry":geometry,"seed":seed,"train_rows":rows.tolist()})
    status_path=folder/"status.json"
    if status_path.exists():
        status=read_json(status_path)
        if status["provenance"]!=provenance: raise ValueError(f"Incompatible run at {folder}")
        if status["status"] in {"complete","failed"}: return status
    seed_all(seed); device=device_name(); model=ScratchModel(geometry).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=EPOCHS)
    train_loader,val_loader,_,_=loaders(index,rows,val_rows,test_rows,seed,workers)
    history=[]; best=-1.; best_epoch=None; start=time.perf_counter()
    try:
        if str(device).startswith("cuda"): torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(1,EPOCHS+1):
            model.train(); sync(device); tick=time.perf_counter(); total=loss_sum=clip_sum=enc_grad=head_grad=0.
            for x,y,_ in train_loader:
                x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True); optimizer.zero_grad(set_to_none=True)
                logits,clip=model(x); loss=F.cross_entropy(logits,y)
                if not torch.isfinite(loss): raise FloatingPointError("nonfinite loss")
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()): raise FloatingPointError("nonfinite gradient")
                enc_grad+=float(model.encoder.blocks[0].weight.grad.norm()); head_grad+=float(model.head.projection.weight.grad.norm())
                optimizer.step(); n=len(x); total+=n; loss_sum+=float(loss.detach())*n; clip_sum+=float(clip)*n
            scheduler.step(); sync(device); seconds=time.perf_counter()-tick
            val=infer(model,val_loader,device); val_top1=float(np.mean(val["truth"]==val["prediction"]))
            record={"epoch":epoch,"train_loss":loss_sum/total,"train_clip_fraction":clip_sum/total,"val_top1":val_top1,
                    "val_clip_fraction":val["clip_fraction"],"val_mean_radius":val["mean_radius"],
                    "val_mean_boundary_utilization":val["mean_boundary_utilization"],"val_max_boundary_utilization":val["max_boundary_utilization"],
                    "inverse_temperature":float(model.logit_scale.detach()),"encoder_first_grad_norm":enc_grad/len(train_loader),
                    "head_grad_norm":head_grad/len(train_loader),"seconds":seconds,"learning_rate":optimizer.param_groups[0]["lr"]}
            history.append(record); pd.DataFrame(history).to_csv(folder/"epochs.csv",index=False)
            if val_top1>best:
                best=val_top1; best_epoch=epoch
                torch.save({"state_dict":model.cpu().state_dict(),"geometry":geometry,"seed":seed,"provenance":provenance},folder/"best.pt")
                model.to(device)
            if epoch==1 or epoch%5==0:
                print(condition,geometry,seed,f"epoch={epoch}",f"val={val_top1:.4f}",f"best={best:.4f}",f"s={seconds:.2f}",flush=True)
        status={"status":"complete","provenance":provenance,"best_val_top1":best,"best_epoch":best_epoch,
                "mean_epoch_seconds":float(np.mean([r["seconds"] for r in history])),"last_train_clip_fraction":history[-1]["train_clip_fraction"],
                "total_seconds":time.perf_counter()-start,"parameters":sum(p.numel() for p in model.parameters()),
                "peak_gpu_bytes":torch.cuda.max_memory_allocated(device) if str(device).startswith("cuda") else 0,"error":None}
    except Exception as exc:
        status={"status":"failed","provenance":provenance,"total_seconds":time.perf_counter()-start,"error":f"{type(exc).__name__}: {exc}"}
        (folder/"failure.txt").write_text(traceback.format_exc())
    write_json(status_path,status); return status


def load_model(condition,geometry,seed,device):
    model=ScratchModel(geometry).to(device)
    model.load_state_dict(torch.load(RUNS/condition/run_name(geometry,seed)/"best.pt",map_location="cpu",weights_only=True)["state_dict"])
    model.eval(); return model


def evaluate_one(condition,geometry,seed,index,train_rows,val_rows,test_rows,classes,taxonomy,class_counts,workers):
    device=device_name(); seed_all(seed)
    _,_,test_loader,gallery_loader=loaders(index,train_rows,val_rows,test_rows,seed,workers)
    model=load_model(condition,geometry,seed,device)
    test=infer(model,test_loader,device,True); gallery=infer(model,gallery_loader,device,True)
    result={"condition":condition,"geometry":geometry,"seed":seed,"best_epoch":read_json(RUNS/condition/run_name(geometry,seed)/"status.json")["best_epoch"],
            "test_clip_fraction":test["clip_fraction"],"test_mean_radius":test["mean_radius"],
            "test_mean_boundary_utilization":test["mean_boundary_utilization"],"test_max_boundary_utilization":test["max_boundary_utilization"],
            "inverse_temperature":float(model.logit_scale.detach()),**classification_metrics(test["truth"],test["prediction"],taxonomy)}
    with torch.no_grad(): neighbors=exact_neighbors(model,test["embeddings"],gallery["embeddings"],10)
    result.update(retrieval_metrics(test["truth"],gallery["truth"],neighbors,[1,5,10],taxonomy))
    pd.DataFrame({"row":test["rows"],"truth":test["truth"],"prediction":test["prediction"]}).to_csv(
        OUT/condition/f"predictions_{run_name(geometry,seed)}.csv",index=False)
    if condition=="longtail50":
        correct=test["truth"]==test["prediction"]; counts=np.array([class_counts[c] for c in range(45)]); order=np.argsort(counts); group=np.empty(45,dtype=int)
        group[order[:15]]=0; group[order[15:30]]=1; group[order[30:]]=2
        for name,code in [("few",0),("medium",1),("many",2)]: result[f"{name}_accuracy"]=float(correct[group[test["truth"]]==code].mean())
        per=[{"condition":condition,"geometry":geometry,"seed":seed,"class_name":classes[c],"train_count":class_counts[c],
              "accuracy":float(correct[test["truth"]==c].mean())} for c in range(45)]
        return result,per
    return result,[]


def run_condition(condition,workers,phase="all",only_geometry=None,only_seed=None):
    x,index,meta=load_cache(); del x
    classes=index.sort_values("label").drop_duplicates("label").class_name.tolist()
    taxonomy=load_taxonomy(ROOT/"configs/nwpu_taxonomy.json",classes,allow_provisional=True)
    train_rows,class_counts=condition_rows(condition,index)
    val_rows=index.loc[index.split.eq("val"),"row"].to_numpy(); test_rows=index.loc[index.split.eq("test"),"row"].to_numpy()
    out=OUT/condition; out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({"label":range(45),"class_name":classes,"train_count":[class_counts[c] for c in range(45)]}).to_csv(out/"train_counts.csv",index=False)
    if phase in {"all","train"}:
        geometries=[only_geometry] if only_geometry else ["cosine","flat","hyperbolic"]
        seeds=[only_seed] if only_seed is not None else SEEDS
        for geometry in geometries:
            for seed in seeds:
                status=train_one(condition,geometry,seed,index,train_rows,val_rows,test_rows,meta,workers)
                print("terminal",condition,geometry,seed,status["status"],status.get("best_val_top1"),flush=True)
        if phase=="train": return
    ledger=[]
    # Gather terminal statuses only after every parallel worker has exited.
    for geometry in ["cosine","flat","hyperbolic"]:
        for seed in SEEDS:
            path=RUNS/condition/run_name(geometry,seed)/"status.json"
            if not path.exists(): raise RuntimeError(f"Missing planned run: {path}")
            status=read_json(path)
            ledger.append({"condition":condition,"geometry":geometry,"seed":seed,**status})
    pd.DataFrame(ledger).to_csv(out/"training_runs.csv",index=False)
    if len(ledger)!=9 or any(r["status"]!="complete" for r in ledger):
        raise RuntimeError("All nine runs must complete before test evaluation")
    tests=[]; per=[]
    for geometry in ["cosine","flat","hyperbolic"]:
        for seed in SEEDS:
            result,detail=evaluate_one(condition,geometry,seed,index,train_rows,val_rows,test_rows,classes,taxonomy,class_counts,workers)
            tests.append(result); per.extend(detail); pd.DataFrame(tests).to_csv(out/"test_by_seed.csv",index=False)
            print("test",condition,geometry,seed,result["top1"],flush=True)
    summarize(pd.DataFrame(tests),["condition","geometry"]).to_csv(out/"test_summary.csv",index=False)
    if per: pd.DataFrame(per).to_csv(out/"per_class.csv",index=False)
    write_json(out/"protocol.json",{**identity(condition,meta),"train_images":len(train_rows),"val_images":len(val_rows),"test_images":len(test_rows),
        "hierarchy":"Li et al. (2022), author-defined and provisional pending human verification",
        "retrieval":"test queries; deterministic train-subset gallery; exact-class relevance"})


def figures():
    FIG.mkdir(parents=True,exist_ok=True); frames=[]
    for condition in ["balanced","lowshot42","longtail50"]:
        d=pd.read_csv(OUT/condition/"test_summary.csv"); frames.append(d[d.metric.eq("top1")])
    top=pd.concat(frames); fig,ax=plt.subplots(figsize=(7.2,4.4)); conditions=["balanced","lowshot42","longtail50"]
    x=np.arange(3); width=.24
    for j,geometry in enumerate(["cosine","flat","hyperbolic"]):
        g=top[top.geometry.eq(geometry)].set_index("condition").loc[conditions]
        ax.bar(x+(j-1)*width,g["mean"],width,yerr=g["std"],label=geometry)
    ax.set_xticks(x,conditions); ax.set_ylabel("test top-1"); ax.legend(); fig.tight_layout(); fig.savefig(FIG/"scratch_top1.pdf"); plt.close(fig)
    # Learning curves use seed means and retain seed variation in the CSV.
    curves=[]
    for condition in conditions:
        for geometry in ["cosine","flat","hyperbolic"]:
            for seed in SEEDS:
                d=pd.read_csv(RUNS/condition/run_name(geometry,seed)/"epochs.csv"); d["condition"]=condition; d["geometry"]=geometry; d["seed"]=seed; curves.append(d)
    curves=pd.concat(curves,ignore_index=True); curves.to_csv(OUT/"learning_curves.csv",index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharey=True)
    for ax,condition in zip(axes,conditions):
        for geometry,g in curves[curves.condition.eq(condition)].groupby("geometry"):
            s=g.groupby("epoch").val_top1.agg(["mean","std"]); ax.plot(s.index,s["mean"],label=geometry); ax.fill_between(s.index,s["mean"]-s["std"],s["mean"]+s["std"],alpha=.2)
        ax.set_title(condition); ax.set_xlabel("epoch")
    axes[0].set_ylabel("validation top-1"); axes[-1].legend(); fig.tight_layout(); fig.savefig(FIG/"scratch_learning_curves.pdf"); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("stage",choices=["balanced","lowshot42","longtail50","figures"]); p.add_argument("--workers",type=int,default=4)
    p.add_argument("--phase",choices=["all","train","finalize"],default="all")
    p.add_argument("--geometry",choices=["cosine","flat","hyperbolic"]); p.add_argument("--seed",type=int,choices=SEEDS); args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True); RUNS.mkdir(parents=True,exist_ok=True)
    if args.stage=="figures": figures()
    else: run_condition(args.stage,args.workers,args.phase,args.geometry,args.seed)


if __name__=="__main__": main()
