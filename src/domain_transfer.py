"""Bidirectional zero-target-tuning transfer over shared NWPU/AID scene classes."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .benchmark_metrics import paired_bootstrap_interval, per_class_accuracy
from .common import ROOT, device_name, fingerprint, read_json, seed_all, write_json
from .datasets import shared_class_mapping, stratified_split
from .extensions import ExtendedHead
from .features import load_cache
from .visual_case_study import GEOMETRIES


def remap(index, class_to_id):
    selected = index[index.class_name.isin(class_to_id)].copy()
    selected["transfer_label"] = selected.class_name.map(class_to_id)
    return selected


def run_one(source, target, source_cache, target_cache, split_id, seed, geometry, epochs=30):
    source_x, source_index, source_manifest = load_cache(source_cache)
    target_x, target_index, target_manifest = load_cache(target_cache)
    if source_manifest.get("dataset", "nwpu") != source or target_manifest.get("dataset", "nwpu") != target:
        raise ValueError("Cache/dataset mismatch")
    source_classes = source_index.sort_values("label").drop_duplicates("label").class_name.tolist()
    target_classes = target_index.sort_values("label").drop_duplicates("label").class_name.tolist()
    mapping = shared_class_mapping(source_classes, target_classes)
    if len(mapping) != 17:
        raise ValueError(f"Expected 17 declared shared classes, found {len(mapping)}")
    canonical_id = {name: i for i, name in enumerate(mapping.canonical)}
    source_to_id = {row.source_class: canonical_id[row.canonical] for row in mapping.itertuples()}
    target_to_id = {row.target_class: canonical_id[row.canonical] for row in mapping.itertuples()}
    source_rows = remap(source_index, source_to_id)
    target_rows = remap(target_index, target_to_id)
    ids = stratified_split(source_rows.rename(columns={"transfer_label": "original_label"})
                           .assign(label=source_rows.transfer_label), 40_000 + split_id, .6)
    tag = f"{source}_to_{target}_split{split_id}_seed{seed}_{geometry}"
    folder = ROOT / "runs" / "transfer" / tag
    folder.mkdir(parents=True, exist_ok=True)
    spec = {"source": source, "target": target, "split_id": split_id, "seed": seed,
            "geometry": geometry, "epochs": epochs, **GEOMETRIES[geometry]}
    provenance = fingerprint({"spec": spec, "source_cache": source_manifest["index_hash"],
                              "target_cache": target_manifest["index_hash"],
                              "mapping": mapping.to_dict("records"),
                              "implementation": Path(__file__).read_text()})
    status_path = folder / "status.json"
    if status_path.exists():
        old = read_json(status_path)
        if old["provenance"] != provenance:
            raise ValueError(f"Incompatible run at {folder}")
        return old

    device = torch.device(device_name())
    train_x = torch.from_numpy(np.asarray(source_x[ids["train"]])).to(device)
    val_x = torch.from_numpy(np.asarray(source_x[ids["val"]])).to(device)
    source_labels = source_rows.set_index("row").transfer_label
    train_y = torch.tensor(source_labels.loc[ids["train"]].to_numpy(), device=device)
    val_y = source_labels.loc[ids["val"]].to_numpy()
    target_ids = target_rows.row.to_numpy()
    test_x = torch.from_numpy(np.asarray(target_x[target_ids])).to(device)
    test_y = target_rows.transfer_label.to_numpy()
    cfg = GEOMETRIES[geometry]
    seed_all(seed)
    head = ExtendedHead(train_x.shape[1], 128, len(mapping), geometry,
                        cfg["curvature"], cfg["clip_norm"]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    generator = torch.Generator().manual_seed(seed)
    history, start = [], time.perf_counter()
    for epoch in range(epochs):
        head.train()
        order = torch.randperm(len(train_x), generator=generator).to(device)
        total = 0.
        for batch in order.split(512):
            optimizer.zero_grad(set_to_none=True)
            logits, _ = head(train_x[batch])
            loss = F.cross_entropy(logits, train_y[batch])
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        scheduler.step()
        head.eval()
        with torch.no_grad():
            val_prediction = torch.cat([head(part)[0].argmax(1).cpu() for part in val_x.split(1024)]).numpy()
        history.append({"epoch": epoch + 1, "loss": total / len(order),
                        "source_val_top1": float(np.mean(val_prediction == val_y))})
    head.eval()
    with torch.no_grad():
        prediction = torch.cat([head(part)[0].argmax(1).cpu() for part in test_x.split(1024)]).numpy()
    metrics = {"target_top1": float(np.mean(prediction == test_y)),
               "target_macro_accuracy": per_class_accuracy(test_y, prediction)}
    torch.save({"state_dict": head.cpu().state_dict(), "spec": spec, "provenance": provenance},
               folder / "head.pt")
    pd.DataFrame(history).to_csv(folder / "epochs.csv", index=False)
    pd.DataFrame({"row": target_ids, "truth": test_y, "prediction": prediction}).to_csv(
        folder / "target_predictions.csv", index=False)
    out = ROOT / "results" / "transfer"
    out.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(out / "shared_classes.csv", index=False)
    status = {"status": "complete", "provenance": provenance, **spec, **metrics,
              "shared_classes": len(mapping), "target_tuning": False,
              "total_seconds": time.perf_counter() - start}
    write_json(status_path, status)
    return status


def summarize():
    records = [read_json(path) for path in sorted((ROOT / "runs" / "transfer").glob("*/status.json"))]
    records = [row for row in records if row.get("status") == "complete"]
    if not records:
        raise RuntimeError("No completed transfer runs")
    frame = pd.DataFrame(records)
    out = ROOT / "results" / "transfer"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "runs.csv", index=False)
    frame.groupby(["source", "target", "geometry"])[
        ["target_top1", "target_macro_accuracy"]].agg(["mean", "std"]).to_csv(out / "summary.csv")
    intervals = []
    for (source, target), group in frame.groupby(["source", "target"]):
        for metric in ["target_top1", "target_macro_accuracy"]:
            for baseline in ["cosine", "flat"]:
                result = paired_bootstrap_interval(group, metric, baseline, "hyperbolic")
                intervals.append({"source": source, "target": target, "metric": metric,
                                  "comparison": f"hyperbolic-minus-{baseline}", **result})
    pd.DataFrame(intervals).to_csv(out / "paired_intervals.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["nwpu", "aid"])
    parser.add_argument("--split-id", type=int, choices=range(5))
    parser.add_argument("--seed", type=int, choices=range(3))
    parser.add_argument("--geometry", choices=list(GEOMETRIES))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if not args.summarize_only:
        sources = [args.source] if args.source else ["nwpu", "aid"]
        splits = [args.split_id] if args.split_id is not None else range(5)
        seeds = [args.seed] if args.seed is not None else range(3)
        geometries = [args.geometry] if args.geometry else GEOMETRIES
        for source in sources:
            target = "aid" if source == "nwpu" else "nwpu"
            for split_id in splits:
                for seed in seeds:
                    for geometry in geometries:
                        result = run_one(source, target, ROOT / "cache" / source,
                                         ROOT / "cache" / target, split_id, seed,
                                         geometry, args.epochs)
                        print(source, target, split_id, seed, geometry,
                              result["target_top1"], flush=True)
    summarize()


if __name__ == "__main__":
    main()
