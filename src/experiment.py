"""Train cached-feature heads, select on validation, evaluate test once selected."""
import argparse
import itertools
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .common import ROOT, config, device_name, fingerprint, read_json, seed_all, sync, write_json
from .features import load_cache
from .geometry import GeometryHead
from .metrics import classification_metrics, exact_neighbors, load_taxonomy, radius_depth_correlation, retrieval_metrics


def specifications(mode, cfg):
    dimensions = [32] if mode == "quick" else cfg["dimensions"]
    curvatures = [1.] if mode == "quick" else cfg["curvatures"]
    for dim in dimensions:
        for seed in cfg["seeds"]:
            yield dict(geometry="euclidean", dim=dim, curvature=1., learnable=False, seed=seed)
        for curvature, learnable in [(c, False) for c in curvatures] + ([(1., True)] if mode == "full" else []):
            for seed in cfg["seeds"]:
                yield dict(geometry="hyperbolic", dim=dim, curvature=curvature, learnable=learnable, seed=seed)


def run_id(spec):
    c = "learned" if spec["learnable"] else str(spec["curvature"])
    return f"{spec['geometry']}_d{spec['dim']}_c{c}_s{spec['seed']}"


def build_head(spec, cfg, input_dim, classes):
    return GeometryHead(input_dim, spec["dim"], classes, spec["geometry"], spec["curvature"],
                        spec["learnable"], cfg["clip_norm"], cfg["temperature"])


@torch.no_grad()
def predict(head, x, batch_size=512):
    outputs, fractions = [], []
    for batch in x.split(batch_size):
        logits, fraction = head(batch)
        outputs.append(logits.argmax(1).cpu().numpy())
        fractions.append(float(fraction) * len(batch))
    return np.concatenate(outputs), sum(fractions) / len(x)


@torch.no_grad()
def embeddings(head, x):
    return torch.cat([head.embed(batch)[0] for batch in x.split(512)])


def save_table(path, records):
    pd.DataFrame(records).to_csv(path, index=False)


def train_run(spec, cfg, data, labels, out, identity, epochs, classes):
    folder = out / run_id(spec)
    folder.mkdir(parents=True, exist_ok=True)
    provenance = fingerprint(dict(spec=spec, config=cfg, cache=identity, epochs=epochs))
    status_path = folder / "status.json"
    if status_path.exists():
        status = read_json(status_path)
        if status["provenance"] != provenance:
            raise ValueError(f"Refusing to reuse incompatible run {folder}; choose another output directory")
        if status["status"] in {"complete", "failed"}:
            return dict(spec, run_id=run_id(spec), **status)
    seed_all(spec["seed"])
    device = data["train"].device
    head = build_head(spec, cfg, data["train"].shape[1], classes).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    # A dedicated CPU generator keeps batch ordering independent of head internals.
    generator = torch.Generator().manual_seed(spec["seed"])
    rows = []
    start = time.perf_counter()
    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(epochs):
            head.train()
            sync(device)
            tick = time.perf_counter()
            order = torch.randperm(len(data["train"]), generator=generator).to(device)
            loss_sum, clipped_sum = 0., 0.
            lr = optimizer.param_groups[0]["lr"]
            for batch in order.split(cfg["batch_size"]):
                optimizer.zero_grad(set_to_none=True)
                logits, fraction = head(data["train"][batch])
                loss = F.cross_entropy(logits, labels["train"][batch])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in head.parameters()):
                    raise FloatingPointError("Nonfinite gradient")
                optimizer.step()
                loss_sum += float(loss.detach()) * len(batch)
                clipped_sum += float(fraction) * len(batch)
            scheduler.step()
            sync(device)
            seconds = time.perf_counter() - tick
            head.eval()
            prediction, val_fraction = predict(head, data["val"])
            validation_top1 = float(np.mean(prediction == labels["val"].cpu().numpy()))
            rows.append(dict(epoch=epoch+1, loss=loss_sum/len(order), train_clip_fraction=clipped_sum/len(order),
                             val_clip_fraction=val_fraction, val_top1=validation_top1,
                             seconds=seconds, learning_rate=lr, curvature=float(head.c.detach())))
            save_table(folder / "epochs.csv", rows)
        # Fixed final epoch, not a test-informed or differently early-stopped checkpoint.
        torch.save({"state_dict": head.cpu().state_dict(), "spec": spec, "provenance": provenance}, folder / "head.pt")
        status = dict(status="complete", provenance=provenance, val_top1=rows[-1]["val_top1"],
                      mean_epoch_seconds=float(np.mean([r["seconds"] for r in rows])),
                      last_train_clip_fraction=rows[-1]["train_clip_fraction"],
                      final_curvature=rows[-1]["curvature"], total_seconds=time.perf_counter()-start,
                      peak_gpu_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                      error=None)
    except Exception as exc:
        status = dict(status="failed", provenance=provenance, error=f"{type(exc).__name__}: {exc}",
                      total_seconds=time.perf_counter()-start)
        (folder / "failure.txt").write_text(traceback.format_exc())
        save_table(folder / "epochs.csv", rows)
    write_json(status_path, status)
    return dict(spec, run_id=run_id(spec), **status)


def select_runs(frame, seeds):
    """A configuration with any failed seed is ineligible for selection."""
    keys = ["geometry", "dim", "curvature", "learnable"]
    candidates = []
    for key, group in frame.groupby(keys, sort=True):
        good = group[group.status == "complete"]
        candidates.append(dict(zip(keys,key), success_count=len(good), failure_count=len(group)-len(good),
                               val_top1_mean=good.val_top1.mean() if len(good) else np.nan,
                               val_top1_std=good.val_top1.std(ddof=1) if len(good)>1 else np.nan))
    candidates = pd.DataFrame(candidates)
    eligible = candidates[candidates.success_count == len(seeds)]
    selected = eligible.sort_values(["geometry","val_top1_mean","dim","learnable","curvature"],
                                     ascending=[True,False,True,True,True]).groupby("geometry", sort=True).head(1)
    return candidates, selected


def evaluate_selected(spec, cfg, data, labels, indices, classes, taxonomy, runs, result_dir):
    folder = runs / run_id(spec)
    model_file = folder / "head.pt"
    artifact = torch.load(model_file, map_location="cpu", weights_only=True)
    head = build_head(spec,cfg,data["train"].shape[1],len(classes)).to(data["train"].device)
    head.load_state_dict(artifact["state_dict"])
    head.eval()
    if set(indices["test"]) & set(indices["train"]):
        raise ValueError("Retrieval query/gallery overlap")
    prediction, fraction = predict(head,data["test"])
    y_test = labels["test"].cpu().numpy()
    out = dict(spec, run_id=run_id(spec), test_clip_fraction=fraction, **classification_metrics(y_test,prediction,taxonomy))
    pd.DataFrame(dict(row=indices["test"],truth=y_test,prediction=prediction)).to_csv(result_dir / f"predictions_{run_id(spec)}.csv",index=False)
    with torch.no_grad():
        test_z, train_z = embeddings(head,data["test"]), embeddings(head,data["train"])
        sync(test_z.device)
        start = time.perf_counter()
        neighbors = exact_neighbors(head,test_z,train_z,max(cfg["retrieval_k"]))
        sync(test_z.device)
        out["retrieval_seconds"] = time.perf_counter()-start
        out.update(retrieval_metrics(y_test,labels["train"].cpu().numpy(),neighbors,cfg["retrieval_k"],taxonomy))
        top_rows = indices["train"][neighbors]
        neighbor_frame = pd.DataFrame(top_rows,columns=[f"rank_{k+1}" for k in range(top_rows.shape[1])])
        neighbor_frame.insert(0,"query_row",indices["test"])
        neighbor_frame.to_csv(result_dir / f"neighbors_{run_id(spec)}.csv",index=False)
        radius = head.radius(test_z).cpu().numpy()
        norm = test_z.norm(dim=1).cpu().numpy()
        radial = pd.DataFrame(dict(row=indices["test"],label=y_test,class_name=np.array(classes)[y_test],
                                  radius=radius,coordinate_norm=norm,
                                  dimensionless_radius=norm*np.sqrt(float(head.c)) if spec["geometry"]=="hyperbolic" else np.nan))
        if taxonomy:
            radial["coarse_class"] = [taxonomy.paths[i][0] for i in y_test]
            radial["parent_class"] = [taxonomy.paths[i][-2] for i in y_test]
        radial.to_csv(result_dir / f"radii_{run_id(spec)}.csv",index=False)
        proto_radii = head.radius(head.prototype_points()).cpu().numpy()
        correlation, reason = radius_depth_correlation(proto_radii,taxonomy)
        out["prototype_radius_depth_spearman"] = correlation
        out["prototype_radius_depth_status"] = reason
        pd.DataFrame(dict(class_name=classes,radius=proto_radii,
                          depth=[len(p) for p in taxonomy.paths] if taxonomy else np.nan)).to_csv(result_dir / f"prototypes_{run_id(spec)}.csv",index=False)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=["quick","full"],default="quick")
    parser.add_argument("--stage",choices=["train","evaluate","all"],default="all")
    parser.add_argument("--geometry",choices=["euclidean","hyperbolic"],help="Train one geometry; selection still reads every available run")
    args = parser.parse_args()
    cfg = config()
    seed_all(cfg["split_seed"])
    x,index,meta = load_cache()
    classes = index.sort_values("label").drop_duplicates("label").class_name.tolist()
    taxonomy = load_taxonomy(ROOT / "configs/nwpu_taxonomy.json", classes)
    if args.mode == "quick":
        index = index[index.quick]
    ids = {s:index.loc[index.split.eq(s),"row"].to_numpy() for s in ["train","val","test"]}
    device = device_name()
    data = {s:torch.from_numpy(np.array(x[rows])).to(device) for s,rows in ids.items()}
    # labels indexed through the original cache, independent of quick filtering
    label_series = index.set_index("row").label
    labels = {s:torch.tensor(label_series.loc[rows].to_numpy(),device=device) for s,rows in ids.items()}
    runs,result_dir = ROOT / "runs" / args.mode,ROOT / "results" / args.mode
    runs.mkdir(parents=True,exist_ok=True)
    result_dir.mkdir(parents=True,exist_ok=True)
    specs = list(specifications(args.mode,cfg))
    epochs = cfg[f"{args.mode}_epochs"]
    identity = dict(index=meta["index_hash"],model=meta["model"],mode=args.mode,
                    implementation=fingerprint({name:(ROOT / "src" / name).read_text() for name in ["geometry.py","experiment.py"]}))
    frame = []
    for spec in specs:
        if args.stage != "evaluate" and (args.geometry is None or spec["geometry"] == args.geometry):
            record = train_run(spec,cfg,data,labels,runs,identity,epochs,len(classes))
            print(f"{run_id(spec)}: {record['status']} val={record.get('val_top1')} epoch_s={record.get('mean_epoch_seconds')}",flush=True)
        else:
            path = runs / run_id(spec) / "status.json"
            if not path.exists():
                continue
            record = dict(spec,run_id=run_id(spec),**read_json(path))
        frame.append(record)
    if not frame:
        raise RuntimeError("No trained runs found")
    frame = pd.DataFrame(frame)
    frame.to_csv(result_dir / "runs.csv",index=False)
    candidates,selected = select_runs(frame,cfg["seeds"])
    candidates.to_csv(result_dir / "validation_sweep.csv",index=False)
    selected.to_csv(result_dir / "selected.csv",index=False)
    if args.stage == "train":
        return
    # Evaluation requires the entire planned grid to be attempted first.
    if len(frame) != len(specs):
        raise RuntimeError("Selection incomplete: finish training all planned configurations first")
    outputs = []
    for row in selected.to_dict("records"):
        for seed in cfg["seeds"]:
            spec = {k:row[k] for k in ["geometry","dim","curvature","learnable"]}
            spec["dim"],spec["seed"] = int(spec["dim"]),seed
            print(f"Test classification and retrieval: {run_id(spec)}",flush=True)
            try:
                output = evaluate_selected(spec,cfg,data,labels,ids,classes,taxonomy,runs,result_dir)
                output["evaluation_status"] = "complete"
            except Exception as exc:
                output = dict(spec,run_id=run_id(spec),evaluation_status="failed",error=f"{type(exc).__name__}: {exc}")
                (result_dir / f"failure_{run_id(spec)}.txt").write_text(traceback.format_exc())
            outputs.append(output)
            save_table(result_dir / "test_by_seed.csv",outputs)
    write_json(result_dir / "protocol.json",dict(mode=args.mode,config=cfg,cache=meta,
        hierarchy_available=taxonomy is not None,selection="mean final-epoch validation top1 across all three seeds",
        hierarchy_status="verified" if taxonomy else "unavailable_missing_verified_source",
        paper_status="not_available_in_workspace", device=device,
        retrieval_relevance="exact class; recall = relevant retrieved / all relevant gallery images; hit = at least one exact-class match",
        test_split="test queries, train gallery; disjoint rows", seeds_interpretation="optimization seeds on a fixed split, not independent dataset samples"))


if __name__ == "__main__":
    main()
