"""One-time extraction. Experiments depend on this cache, never on timm."""
import argparse
import importlib.metadata
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .common import ROOT, config, device_name, fingerprint, read_json, seed_all, sync, write_json


class Images(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            with Image.open(self.paths[i]) as im:
                return i, self.transform(im.convert("RGB")), ""
        except Exception as exc:
            return i, torch.zeros(3, 224, 224), f"{type(exc).__name__}: {exc}"


def inventory(root):
    records = []
    directories = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    classes = [p for p in directories if any(q.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif"} for q in p.iterdir())]
    if len(classes) != 45:
        raise ValueError(f"Expected 45 image class directories, found {len(classes)}")
    for label, folder in enumerate(classes):
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif"}:
                s = p.stat()
                records.append(dict(path=str(p.resolve()), label=label, class_name=folder.name,
                                    size=s.st_size, mtime_ns=s.st_mtime_ns))
    return records


def assign_splits(index, seed, quick_per_class):
    """Fixed split; the quick subset is nested within each full split."""
    index = index.copy()
    index["split"] = ""
    index["quick"] = False
    rng = np.random.default_rng(seed)
    for _, group in index.groupby("label", sort=True):
        order = rng.permutation(group.index.to_numpy())
        n = len(order)
        if n < quick_per_class:
            raise ValueError("Too few valid images for the declared quick subset")
        a, b = int(.6 * n), int(.8 * n)
        parts = [order[:a], order[a:b], order[b:]]
        nq = [int(.6 * quick_per_class), int(.2 * quick_per_class)]
        nq.append(quick_per_class - sum(nq))
        for split, part, count in zip(["train", "val", "test"], parts, nq):
            index.loc[part, "split"] = split
            index.loc[part[:count], "quick"] = True
    return index


def load_cache(cache=None):
    cache = Path(cache or ROOT / "cache/nwpu")
    meta = read_json(cache / "manifest.json")
    if not meta.get("complete"):
        raise RuntimeError("Feature cache is incomplete; run extraction explicitly")
    index = pd.read_csv(cache / "index.csv")
    x = np.load(cache / "features.npy", mmap_mode="r")
    if len(x) != len(index) or not np.array_equal(index.row, np.arange(len(index))):
        raise ValueError("Feature/index alignment failed")
    if fingerprint(index.to_dict("records")) != meta["index_hash"]:
        raise ValueError("Index changed since extraction")
    if list(x.shape) != meta["shape"] or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Invalid feature matrix")
    if meta["model"] != config()["model"] or meta["split_seed"] != config()["split_seed"]:
        raise ValueError("Cache/config mismatch; use a separate explicit cache directory")
    if not index.groupby("label").quick.sum().eq(config()["quick_per_class"]).all():
        raise ValueError("Cached quick subset does not match quick_per_class in config")
    return x, index, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=config()["dataset_root"])
    parser.add_argument("--cache", default=str(ROOT / "cache/nwpu"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cfg, cache = config(), Path(args.cache)
    records = inventory(Path(args.root))
    identity = fingerprint(records)
    if (cache / "manifest.json").exists():
        _, _, meta = load_cache(cache)
        if meta["inventory_hash"] != identity:
            raise ValueError("Dataset inventory changed; refusing to reuse or overwrite cache")
        print("Verified existing cache; no extraction performed.")
        return
    cache.mkdir(parents=True, exist_ok=True)
    # Never overwrite partial work; an interrupted extraction remains inspectable.
    if (cache / "features.partial.npy").exists():
        raise RuntimeError("Partial extraction exists. Inspect it and use a new --cache directory.")
    import timm
    from torchvision import transforms
    seed_all(cfg["split_seed"])
    device = device_name()
    model = timm.create_model(cfg["model"], pretrained=True, num_classes=0).eval().to(device)
    model.requires_grad_(False)
    data_cfg = timm.data.resolve_model_data_config(model)
    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.ToTensor(), transforms.Normalize(data_cfg["mean"], data_cfg["std"])])
    loader = DataLoader(Images([r["path"] for r in records], transform), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, pin_memory=device == "cuda")
    matrix = np.lib.format.open_memmap(cache / "features.partial.npy", mode="w+", dtype="float32",
                                      shape=(len(records), model.num_features))
    failures, valid = [], []
    sync(device)
    start = time.perf_counter()
    with torch.inference_mode():
        for step, (rows, images, errors) in enumerate(loader):
            good = torch.tensor([not e for e in errors], dtype=torch.bool)
            for row, error in zip(rows.tolist(), errors):
                if error:
                    failures.append(dict(path=records[row]["path"], error=error))
            if good.any():
                selected = rows[good].numpy()
                matrix[selected] = model(images[good].to(device, non_blocking=True)).cpu().numpy()
                valid.extend(selected.tolist())
            if step % 20 == 0:
                print(f"extraction: {min((step+1)*args.batch_size, len(records))}/{len(records)}", flush=True)
    sync(device)
    elapsed = time.perf_counter() - start
    matrix.flush()
    pd.DataFrame(failures, columns=["path", "error"]).to_csv(cache / "unreadable.csv", index=False)
    index = pd.DataFrame([records[i] for i in valid])
    index = assign_splits(index, cfg["split_seed"], cfg["quick_per_class"])
    index.insert(0, "row", np.arange(len(index)))
    if len(valid) == len(records):
        del matrix
        (cache / "features.partial.npy").rename(cache / "features.npy")
    else:
        np.save(cache / "features.npy", np.asarray(matrix[valid]))
        del matrix  # Keep partial artifact for diagnosis; never touch source images.
    index.to_csv(cache / "index.csv", index=False)
    # Hash the persisted representation, matching subsequent reads.
    index = pd.read_csv(cache / "index.csv")
    meta = dict(complete=True, model=cfg["model"], pretrained_cfg=model.pretrained_cfg,
                preprocessing=dict(resize=[224,224], interpolation="bicubic", mean=data_cfg["mean"], std=data_cfg["std"], augmentation=False),
                inventory_hash=identity, index_hash=fingerprint(index.to_dict("records")),
                shape=[len(index), model.num_features], split_seed=cfg["split_seed"],
                seconds=elapsed, unreadable=len(failures), device=device,
                gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                versions={m: importlib.metadata.version(m) for m in ["torch","torchvision","timm","numpy","pandas"]})
    write_json(cache / "manifest.json", meta)
    print(f"Saved {len(index)} features in {elapsed:.1f}s; unreadable={len(failures)}")


if __name__ == "__main__":
    main()
