"""Equal-width test comparison, with width anchored by Euclidean validation."""
import argparse
import traceback

import numpy as np
import pandas as pd
import torch

from .common import ROOT, config, device_name, seed_all, write_json
from .experiment import evaluate_selected, run_id
from .features import load_cache
from .metrics import load_taxonomy
from .report import summarize


def choose_matched(selected, sweep, seed_count):
    anchor = selected[selected.geometry == "euclidean"].iloc[0]
    width = int(anchor.dim)
    candidates = sweep[(sweep.geometry == "hyperbolic") & (sweep.dim == width) & (sweep.success_count == seed_count)]
    if candidates.empty:
        raise RuntimeError("No successful hyperbolic configuration at the validation-anchored width")
    curved = candidates.sort_values(["val_top1_mean","learnable","curvature"],ascending=[False,True,True]).iloc[0]
    return pd.DataFrame([anchor,curved])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=["quick","full"],default="full")
    args = parser.parse_args()
    cfg = config()
    seed_all(cfg["split_seed"])
    result = ROOT / "results" / args.mode
    selected = pd.read_csv(result / "selected.csv")
    sweep = pd.read_csv(result / "validation_sweep.csv")
    chosen = choose_matched(selected,sweep,len(cfg["seeds"]))
    width = int(chosen.iloc[0].dim)
    destination = result / "matched"
    destination.mkdir(parents=True,exist_ok=True)
    chosen.to_csv(destination / "selected.csv",index=False)
    x,index,meta = load_cache()
    classes = index.sort_values("label").drop_duplicates("label").class_name.tolist()
    taxonomy = load_taxonomy(ROOT / "configs/nwpu_taxonomy.json",classes)
    view = index[index.quick] if args.mode == "quick" else index
    ids = {s:view.loc[view.split.eq(s),"row"].to_numpy() for s in ["train","val","test"]}
    device = device_name()
    data = {s:torch.from_numpy(np.array(x[rows])).to(device) for s,rows in ids.items()}
    label_series = index.set_index("row").label
    labels = {s:torch.tensor(label_series.loc[rows].to_numpy(),device=device) for s,rows in ids.items()}
    records = []
    for row in chosen.to_dict("records"):
        for seed in cfg["seeds"]:
            spec = dict(geometry=row["geometry"],dim=width,curvature=float(row["curvature"]),learnable=bool(row["learnable"]),seed=seed)
            print(f"Matched-width evaluation: {run_id(spec)}",flush=True)
            try:
                record = evaluate_selected(spec,cfg,data,labels,ids,classes,taxonomy,ROOT / "runs" / args.mode,destination)
                record["evaluation_status"] = "complete"
            except Exception as exc:
                record = dict(spec,run_id=run_id(spec),evaluation_status="failed",error=f"{type(exc).__name__}: {exc}")
                (destination / f"failure_{run_id(spec)}.txt").write_text(traceback.format_exc())
            records.append(record)
            pd.DataFrame(records).to_csv(destination / "test_by_seed.csv",index=False)
    frame = pd.DataFrame(records)
    metadata = {"geometry","dim","curvature","learnable","seed","run_id","evaluation_status","error","prototype_radius_depth_status"}
    metrics = [c for c in frame.columns if c not in metadata and pd.api.types.is_numeric_dtype(frame[c])]
    summary = summarize(frame[frame.evaluation_status == "complete"],["geometry"],metrics)
    summary.to_csv(destination / "test_summary.csv",index=False)
    runs = pd.read_csv(result / "runs.csv")
    keys = ["geometry","dim","curvature","learnable"]
    costs = runs[runs.status == "complete"].merge(chosen[keys],on=keys)
    summarize(costs,["geometry"],["mean_epoch_seconds","total_seconds","peak_gpu_bytes"]).to_csv(destination / "cost_summary.csv",index=False)
    write_json(destination / "protocol.json",dict(width=width,
        selection="Width from the Euclidean validation winner; hyperbolic curvature/learnability chosen by mean validation top1 at that same width, using three successful seeds. No test-based choices.",
        cache_index_hash=meta["index_hash"],hierarchy_available=taxonomy is not None,
        status="complete" if frame.evaluation_status.eq("complete").all() else "incomplete"))


if __name__ == "__main__":
    main()
