"""Dataset inventories and split helpers shared by the tutorial workflows."""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
DATASETS = {
    "nwpu": {"classes": 45, "root_env": "NWPU_ROOT"},
    "aid": {"classes": 30, "root_env": "AID_ROOT"},
    "rssdivcs": {"classes": 70, "root_env": "RSSDIVCS_ROOT"},
}


def resolve_root(dataset, supplied=None, legacy_root=None):
    """Resolve an explicit or environment-provided dataset root."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}; choose from {sorted(DATASETS)}")
    value = supplied or os.environ.get(DATASETS[dataset]["root_env"])
    if dataset == "nwpu" and not value:
        value = legacy_root
    if not value:
        raise ValueError(f"Pass --root or set {DATASETS[dataset]['root_env']}")
    root = Path(value).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    return root


def _record(path, label, class_name):
    stat = path.stat()
    return dict(path=str(path.resolve()), label=int(label), class_name=str(class_name),
                size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def folder_inventory(root, expected_classes):
    """Inventory a class-folder dataset in deterministic class/path order."""
    folders = []
    for folder in sorted(p for p in Path(root).iterdir() if p.is_dir() and not p.name.startswith(".")):
        images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if images:
            folders.append((folder, images))
    if len(folders) != expected_classes:
        raise ValueError(f"Expected {expected_classes} image class directories, found {len(folders)}")
    return [_record(path, label, folder.name)
            for label, (folder, images) in enumerate(folders) for path in images]


def rssdivcs_inventory(root):
    """Follow images.mat exactly so one-based official split locations remain valid."""
    root = Path(root)
    metadata = loadmat(root / "files" / "images.mat", squeeze_me=True)
    names = [str(x).strip() for x in np.asarray(metadata["all_classes"]).reshape(-1)]
    labels = np.asarray(metadata["labels"]).reshape(-1).astype(int) - 1
    raw_paths = [str(x).strip() for x in np.asarray(metadata["image_files"]).reshape(-1)]
    if len(names) != 70 or len(labels) != len(raw_paths):
        raise ValueError("Invalid RSSDIVCS images.mat dimensions")
    records = []
    for raw, label in zip(raw_paths, labels):
        bits = Path(raw).parts
        path = root / "images" / bits[-2] / bits[-1]
        if not path.is_file():
            raise FileNotFoundError(path)
        records.append(_record(path, label, names[label]))
    counts = pd.Series(labels).value_counts().sort_index()
    if len(counts) != 70 or not counts.eq(800).all():
        raise ValueError("RSSDIVCS must contain 70 classes with 800 indexed images each")
    return records


def inventory(dataset, root):
    if dataset == "rssdivcs":
        return rssdivcs_inventory(root)
    return folder_inventory(root, DATASETS[dataset]["classes"])


def stratified_split(index, seed, train_fraction, val_fraction_of_train=.2):
    """Return train/val/test row IDs; validation is carved from training."""
    if not 0 < train_fraction < 1 or not 0 < val_fraction_of_train < 1:
        raise ValueError("Split fractions must lie strictly between zero and one")
    rng = np.random.default_rng(seed)
    output = {key: [] for key in ["train", "val", "test"]}
    for _, group in index.groupby("label", sort=True):
        order = rng.permutation(group.row.to_numpy())
        train_pool = int(round(train_fraction * len(order)))
        validation = int(round(val_fraction_of_train * train_pool))
        output["val"].extend(order[:validation])
        output["train"].extend(order[validation:train_pool])
        output["test"].extend(order[train_pool:])
    return {key: np.asarray(sorted(value), dtype=int) for key, value in output.items()}


def normalize_scene_name(name):
    value = re.sub(r"[^a-z0-9]", "", str(name).lower().replace("&", "and"))
    return {"port": "harbor", "parking": "parkinglot", "storagetanks": "storagetank"}.get(value, value)


def shared_class_mapping(source_classes, target_classes):
    """Match cross-dataset classes conservatively after declared aliases."""
    source = {normalize_scene_name(x): x for x in source_classes}
    target = {normalize_scene_name(x): x for x in target_classes}
    keys = sorted(source.keys() & target.keys())
    return pd.DataFrame({"canonical": keys,
                         "source_class": [source[k] for k in keys],
                         "target_class": [target[k] for k in keys]})


def rssdivcs_split(root, protocol, split_id):
    """Read an official RSSDIVCS split and convert MATLAB indices to zero-based rows."""
    if protocol not in {43, 52, 61} or split_id not in range(10):
        raise ValueError("protocol must be 43/52/61 and split_id must be 0..9")
    data = loadmat(Path(root) / "files" / f"{protocol}_splits.mat", squeeze_me=True)
    result = {"all_classes": [str(x).strip() for x in np.asarray(data["all_classes"]).reshape(-1)]}
    for name in ["seen_class_ids", "unseen_class_ids", "train_zsl_loc", "train_gzsl_loc",
                 "test_seen_loc", "test_unseen_loc"]:
        result[name] = np.asarray(data[f"{name}_{split_id}"]).reshape(-1).astype(int) - 1
    return result
