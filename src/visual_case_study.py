"""AID/NWPU frozen-feature classification and unimodal retrieval replications."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .benchmark_metrics import paired_bootstrap_interval, per_class_accuracy, ranked_retrieval_metrics
from .common import ROOT, device_name, fingerprint, read_json, seed_all, sync, write_json
from .datasets import stratified_split
from .extensions import ExtendedHead
from .features import load_cache
from .metrics import exact_neighbors


GEOMETRIES = {
    "cosine": {"curvature": 0.0, "clip_norm": 0.0},
    "flat": {"curvature": 0.0, "clip_norm": 4.0},
    "hyperbolic": {"curvature": 0.01, "clip_norm": 4.0},
}


def _paths(dataset, train_fraction, split_id, seed, geometry):
    tag = f"train{int(train_fraction * 100)}_split{split_id}_seed{seed}_{geometry}"
    return ROOT / "runs" / "visual" / dataset / tag, ROOT / "results" / "visual" / dataset


def _tensor_rows(features, rows, device):
    return torch.from_numpy(np.asarray(features[rows])).to(device)


@torch.no_grad()
def _predict(head, x, batch=1024):
    return torch.cat([head(part)[0].argmax(1).cpu() for part in x.split(batch)]).numpy()


def run_one(dataset, cache, train_fraction, split_id, seed, geometry, epochs=30):
    features, index, manifest = load_cache(cache)
    cached_dataset = manifest.get("dataset", "nwpu")
    if cached_dataset != dataset:
        raise ValueError(f"Expected {dataset} cache, found {cached_dataset}")
    ids = stratified_split(index, 10_000 + split_id, train_fraction)
    run_dir, result_dir = _paths(dataset, train_fraction, split_id, seed, geometry)
    run_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    cfg = GEOMETRIES[geometry]
    spec = {"dataset": dataset, "train_fraction": train_fraction, "split_id": split_id,
            "seed": seed, "geometry": geometry, **cfg, "dim": 128, "epochs": epochs}
    provenance = fingerprint({"spec": spec, "cache": manifest["index_hash"],
                              "implementation": Path(__file__).read_text()})
    status_path = run_dir / "status.json"
    if status_path.exists():
        old = read_json(status_path)
        if old["provenance"] != provenance:
            raise ValueError(f"Incompatible completed run at {run_dir}")
        return old

    device = torch.device(device_name())
    x = {part: _tensor_rows(features, rows, device) for part, rows in ids.items()}
    labels = index.set_index("row").label
    y = {part: torch.tensor(labels.loc[rows].to_numpy(), device=device) for part, rows in ids.items()}
    classes = int(index.label.nunique())
    seed_all(seed)
    head = ExtendedHead(x["train"].shape[1], 128, classes, geometry,
                        cfg["curvature"], cfg["clip_norm"]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    generator = torch.Generator().manual_seed(seed)
    history, start = [], time.perf_counter()
    for epoch in range(epochs):
        head.train()
        order = torch.randperm(len(x["train"]), generator=generator).to(device)
        loss_sum = clip_sum = 0.0
        sync(device)
        tick = time.perf_counter()
        for batch in order.split(512):
            optimizer.zero_grad(set_to_none=True)
            logits, clipped = head(x["train"][batch])
            loss = F.cross_entropy(logits, y["train"][batch])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch)
            clip_sum += float(clipped) * len(batch)
        scheduler.step()
        head.eval()
        validation = _predict(head, x["val"])
        history.append({"epoch": epoch + 1, "loss": loss_sum / len(order),
                        "val_top1": float(np.mean(validation == y["val"].cpu().numpy())),
                        "train_clip_fraction": clip_sum / len(order),
                        "seconds": time.perf_counter() - tick})
        pd.DataFrame(history).to_csv(run_dir / "epochs.csv", index=False)

    head.eval()
    truth = y["test"].cpu().numpy()
    prediction = _predict(head, x["test"])
    with torch.no_grad():
        query = torch.cat([head.embed(part)[0] for part in x["test"].split(1024)])
        gallery = torch.cat([head.embed(part)[0] for part in x["train"].split(1024)])
        ranking = exact_neighbors(head, query, gallery, len(gallery))
    gallery_truth = y["train"].cpu().numpy()
    metrics = {"top1": float(np.mean(prediction == truth)),
               "macro_accuracy": per_class_accuracy(truth, prediction),
               **ranked_retrieval_metrics(truth, gallery_truth, ranking)}
    torch.save({"state_dict": head.cpu().state_dict(), "spec": spec, "provenance": provenance},
               run_dir / "head.pt")
    pd.DataFrame({"row": ids["test"], "truth": truth, "prediction": prediction}).to_csv(
        run_dir / "predictions.csv", index=False)
    status = {"status": "complete", "provenance": provenance, **spec, **metrics,
              "total_seconds": time.perf_counter() - start,
              "final_clip_fraction": history[-1]["train_clip_fraction"]}
    write_json(status_path, status)
    return status


def summarize(dataset):
    statuses = []
    root = ROOT / "runs" / "visual" / dataset
    for path in sorted(root.glob("*/status.json")):
        record = read_json(path)
        if record.get("status") == "complete":
            statuses.append(record)
    if not statuses:
        raise RuntimeError(f"No completed {dataset} runs")
    frame = pd.DataFrame(statuses)
    out = ROOT / "results" / "visual" / dataset
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "runs.csv", index=False)
    metrics = ["top1", "macro_accuracy", "map", "precision@10", "recall@10"]
    summary = frame.groupby(["train_fraction", "geometry"])[metrics].agg(["mean", "std"])
    summary.to_csv(out / "summary.csv")
    intervals = []
    for fraction, group in frame.groupby("train_fraction"):
        for metric in metrics:
            for baseline in ["cosine", "flat"]:
                result = paired_bootstrap_interval(group, metric, baseline, "hyperbolic")
                intervals.append({"train_fraction": fraction, "metric": metric,
                                  "comparison": f"hyperbolic-minus-{baseline}", **result})
    pd.DataFrame(intervals).to_csv(out / "paired_intervals.csv", index=False)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["aid", "nwpu"], default="aid")
    parser.add_argument("--cache")
    parser.add_argument("--train-fraction", type=float, choices=[.2, .5, .6])
    parser.add_argument("--split-id", type=int, choices=range(5))
    parser.add_argument("--seed", type=int, choices=range(3))
    parser.add_argument("--geometry", choices=list(GEOMETRIES))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if not args.summarize_only:
        fractions = [args.train_fraction] if args.train_fraction else ([.2, .5] if args.dataset == "aid" else [.6])
        splits = [args.split_id] if args.split_id is not None else range(5)
        seeds = [args.seed] if args.seed is not None else range(3)
        geometries = [args.geometry] if args.geometry else GEOMETRIES
        cache = args.cache or ROOT / "cache" / args.dataset
        for fraction in fractions:
            for split_id in splits:
                for seed in seeds:
                    for geometry in geometries:
                        result = run_one(args.dataset, cache, fraction, split_id, seed,
                                         geometry, args.epochs)
                        print(args.dataset, fraction, split_id, seed, geometry, result["top1"], flush=True)
    summarize(args.dataset)


if __name__ == "__main__":
    main()
