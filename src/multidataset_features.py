"""Extract frozen features for AID or RSSDIVCS without changing legacy NWPU artifacts."""
import argparse
import importlib.metadata
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .common import ROOT, config, device_name, fingerprint, seed_all, sync, write_json
from .datasets import inventory, resolve_root
from .features import Images, assign_splits, load_cache


def extract(dataset, root, cache, batch_size=128, workers=4):
    cfg, cache = config(), Path(cache)
    records = inventory(dataset, root)
    identity = fingerprint(records)
    if (cache / "manifest.json").exists():
        _, _, meta = load_cache(cache)
        if meta.get("dataset") != dataset:
            raise ValueError(f"Expected {dataset} cache, found {meta.get('dataset', 'legacy-nwpu')}")
        if meta["inventory_hash"] != identity:
            raise ValueError("Dataset inventory changed; use a new cache directory")
        print("Verified existing cache; no extraction performed.")
        return
    cache.mkdir(parents=True, exist_ok=True)
    partial = cache / "features.partial.npy"
    if partial.exists():
        raise RuntimeError(f"Partial extraction exists at {partial}; inspect it and choose a new cache")

    import timm
    from torchvision import transforms
    seed_all(cfg["split_seed"])
    device = device_name()
    model = timm.create_model(cfg["model"], pretrained=True, num_classes=0).eval().to(device)
    model.requires_grad_(False)
    data_cfg = timm.data.resolve_model_data_config(model)
    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(data_cfg["mean"], data_cfg["std"]),
    ])
    loader = DataLoader(Images([r["path"] for r in records], transform), batch_size=batch_size,
                        shuffle=False, num_workers=workers, pin_memory=device == "cuda")
    matrix = np.lib.format.open_memmap(partial, mode="w+", dtype="float32",
                                      shape=(len(records), model.num_features))
    failures, valid = [], []
    sync(device)
    start = time.perf_counter()
    with torch.inference_mode():
        for step, (rows, images, errors) in enumerate(loader):
            good = torch.tensor([not error for error in errors], dtype=torch.bool)
            for row, error in zip(rows.tolist(), errors):
                if error:
                    failures.append({"path": records[row]["path"], "error": error})
            if good.any():
                selected = rows[good].numpy()
                matrix[selected] = model(images[good].to(device, non_blocking=True)).cpu().numpy()
                valid.extend(selected.tolist())
            if step % 20 == 0:
                print(f"{dataset}: {min((step + 1) * batch_size, len(records))}/{len(records)}", flush=True)
    sync(device)
    elapsed = time.perf_counter() - start
    matrix.flush()
    pd.DataFrame(failures, columns=["path", "error"]).to_csv(cache / "unreadable.csv", index=False)
    index = pd.DataFrame([records[i] for i in valid])
    quick_per_class = min(cfg["quick_per_class"], int(index.groupby("label").size().min()))
    index = assign_splits(index, cfg["split_seed"], quick_per_class)
    index.insert(0, "row", np.arange(len(index)))
    if len(valid) == len(records):
        del matrix
        partial.rename(cache / "features.npy")
    else:
        np.save(cache / "features.npy", np.asarray(matrix[valid]))
        del matrix
    index.to_csv(cache / "index.csv", index=False)
    index = pd.read_csv(cache / "index.csv")
    meta = {
        "complete": True,
        "dataset": dataset,
        "dataset_root_name": Path(root).name,
        "class_names": index.sort_values("label").drop_duplicates("label").class_name.tolist(),
        "model": cfg["model"],
        "pretrained_cfg": model.pretrained_cfg,
        "preprocessing": {"resize": [224, 224], "interpolation": "bicubic",
                          "mean": data_cfg["mean"], "std": data_cfg["std"], "augmentation": False},
        "inventory_hash": identity,
        "index_hash": fingerprint(index.to_dict("records")),
        "shape": [len(index), model.num_features],
        "split_seed": cfg["split_seed"],
        "quick_per_class": quick_per_class,
        "seconds": elapsed,
        "unreadable": len(failures),
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "versions": {m: importlib.metadata.version(m)
                     for m in ["torch", "torchvision", "timm", "numpy", "pandas"]},
    }
    write_json(cache / "manifest.json", meta)
    print(f"Saved {len(index)} {dataset} features in {elapsed:.1f}s; unreadable={len(failures)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["aid", "rssdivcs"], required=True)
    parser.add_argument("--root", help="Dataset root; alternatively set AID_ROOT or RSSDIVCS_ROOT")
    parser.add_argument("--cache", help="Default: cache/<dataset>")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = resolve_root(args.dataset, args.root)
    extract(args.dataset, root, args.cache or ROOT / "cache" / args.dataset,
            args.batch_size, args.workers)


if __name__ == "__main__":
    main()
