"""RSSDIVCS class-semantic retrieval and zero/generalized-zero-shot recognition."""
import argparse
import math
import time
from pathlib import Path

import geoopt
import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat
from torch import nn
from torch.nn import functional as F

from .benchmark_metrics import class_ranking_metrics, paired_bootstrap_interval, per_class_accuracy
from .common import ROOT, device_name, fingerprint, read_json, seed_all, write_json
from .datasets import resolve_root, rssdivcs_split
from .features import load_cache
from .geometry import clip_tangent, poincare_pairwise


GEOMETRIES = {
    "cosine": {"curvature": 0.0, "clip_norm": 0.0},
    "flat": {"curvature": 0.0, "clip_norm": 4.0},
    "hyperbolic": {"curvature": 0.01, "clip_norm": 4.0},
}
GAMMAS = [0.0, .25, .5, 1.0, 2.0, 4.0, 8.0]


class SemanticGeometryModel(nn.Module):
    """Matched visual/semantic adapters with geometry-specific comparison only."""
    def __init__(self, visual_dim, semantic_dim, dim, geometry, curvature=.01, clip_norm=4.):
        super().__init__()
        self.geometry = geometry
        self.clip_norm = float(clip_norm)
        self.register_buffer("fixed_c", torch.tensor(float(curvature)))
        self.visual = nn.Linear(visual_dim, dim)
        self.semantic = nn.Linear(semantic_dim, dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    @property
    def c(self):
        return self.fixed_c

    def points(self, value):
        if self.geometry == "cosine":
            return F.normalize(value, dim=-1), value.new_tensor(0.)
        value, clipped = clip_tangent(value, self.clip_norm)
        if self.geometry == "flat":
            return value, clipped
        return geoopt.manifolds.stereographic.math.expmap0(value, k=-self.c), clipped

    def image_points(self, images):
        return self.points(self.visual(images))

    def semantic_points(self, semantics):
        return self.points(self.semantic(semantics))

    def similarity(self, images, semantics):
        image_points, image_clip = self.image_points(images)
        semantic_points, semantic_clip = self.semantic_points(semantics)
        if self.geometry == "cosine":
            scores = image_points @ semantic_points.T
        elif self.geometry == "flat":
            scores = -2 * torch.cdist(image_points, semantic_points)
        else:
            scores = -poincare_pairwise(image_points, semantic_points, self.c)
        scale = self.logit_scale.clamp(max=math.log(100.)).exp()
        return scores * scale, (image_clip + semantic_clip) / 2


def load_semantics(root, protocol, source):
    path = Path(root) / "files" / f"{source}_{protocol}_splits.mat"
    data = loadmat(path, squeeze_me=True)
    names = [str(x).strip() for x in np.asarray(data["allclasses_names"]).reshape(-1)]
    matrix = np.asarray(data["att"], dtype=np.float32)
    if matrix.shape[1] == len(names):
        matrix = matrix.T
    if matrix.shape[0] != len(names):
        raise ValueError(f"Semantic matrix {matrix.shape} does not align with {len(names)} classes")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.maximum(norms, 1e-12)
    return names, matrix, path


def validate_official_split(index, split):
    labels = index.set_index("row").label.to_numpy()
    seen, unseen = set(split["seen_class_ids"]), set(split["unseen_class_ids"])
    if seen & unseen or seen | unseen != set(range(70)):
        raise ValueError("Official seen/unseen classes are not a partition")
    checks = {
        "train_gzsl_loc": seen,
        "train_zsl_loc": seen,
        "test_seen_loc": seen,
        "test_unseen_loc": unseen,
    }
    for key, allowed in checks.items():
        rows = split[key]
        if rows.min() < 0 or rows.max() >= len(index) or not set(labels[rows]).issubset(allowed):
            raise ValueError(f"Invalid or leaking official rows in {key}")
    if set(split["train_gzsl_loc"]) & set(split["test_seen_loc"]):
        raise ValueError("Official GZSL train and seen-test rows overlap")


def pseudo_validation(index, train_rows, seen_classes, split_id):
    rng = np.random.default_rng(30_000 + split_id)
    pseudo_unseen = np.sort(rng.choice(seen_classes, max(2, round(.2 * len(seen_classes))), replace=False))
    pseudo_seen = np.asarray(sorted(set(seen_classes) - set(pseudo_unseen)))
    labels = index.set_index("row").label
    train, val_seen, val_unseen = [], [], []
    for cls in seen_classes:
        rows = np.asarray(sorted(r for r in train_rows if labels.loc[r] == cls))
        rows = rng.permutation(rows)
        if cls in set(pseudo_unseen):
            val_unseen.extend(rows)
        else:
            cut = max(1, round(.2 * len(rows)))
            val_seen.extend(rows[:cut])
            train.extend(rows[cut:])
    return (np.asarray(sorted(train)), np.asarray(sorted(val_seen)),
            np.asarray(sorted(val_unseen)), pseudo_seen, pseudo_unseen)


def train_model(features, index, semantics, train_rows, classes, geometry, seed, epochs):
    device = torch.device(device_name())
    cfg = GEOMETRIES[geometry]
    seed_all(seed)
    model = SemanticGeometryModel(features.shape[1], semantics.shape[1], 128, geometry,
                                  cfg["curvature"], cfg["clip_norm"]).to(device)
    x = torch.from_numpy(np.asarray(features[train_rows])).to(device)
    all_y = index.set_index("row").label
    global_y = torch.tensor(all_y.loc[train_rows].to_numpy(), device=device)
    classes_t = torch.tensor(classes, device=device, dtype=torch.long)
    mapping = torch.full((70,), -1, dtype=torch.long, device=device)
    mapping[classes_t] = torch.arange(len(classes_t), device=device)
    y = mapping[global_y]
    if (y < 0).any():
        raise ValueError("Training rows contain a class outside the declared training classes")
    semantic = torch.from_numpy(semantics[classes]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    generator = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(x), generator=generator).to(device)
        loss_sum = clip_sum = 0.0
        tick = time.perf_counter()
        for batch in order.split(512):
            optimizer.zero_grad(set_to_none=True)
            logits, clipped = model.similarity(x[batch], semantic)
            loss = F.cross_entropy(logits, y[batch])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite semantic training loss")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch)
            clip_sum += float(clipped) * len(batch)
        scheduler.step()
        history.append({"epoch": epoch + 1, "loss": loss_sum / len(order),
                        "clip_fraction": clip_sum / len(order),
                        "seconds": time.perf_counter() - tick})
    return model.eval(), history


@torch.no_grad()
def score_rows(model, features, rows, semantics, batch_size=1024):
    device = next(model.parameters()).device
    semantic = torch.from_numpy(semantics).to(device)
    outputs = []
    for start in range(0, len(rows), batch_size):
        batch = torch.from_numpy(np.asarray(features[rows[start:start + batch_size]])).to(device)
        outputs.append(model.similarity(batch, semantic)[0].cpu())
    return torch.cat(outputs).numpy()


def calibrated_metrics(seen_scores, seen_truth, unseen_scores, unseen_truth,
                       seen_classes, unseen_classes, gamma):
    calibrated_seen = seen_scores.copy()
    calibrated_unseen = unseen_scores.copy()
    calibrated_seen[:, seen_classes] -= gamma
    calibrated_unseen[:, seen_classes] -= gamma
    seen_pred = calibrated_seen.argmax(1)
    unseen_pred = calibrated_unseen.argmax(1)
    seen_acc = per_class_accuracy(seen_truth, seen_pred, seen_classes)
    unseen_acc = per_class_accuracy(unseen_truth, unseen_pred, unseen_classes)
    harmonic = 2 * seen_acc * unseen_acc / (seen_acc + unseen_acc) if seen_acc + unseen_acc else 0.
    return seen_acc, unseen_acc, harmonic, calibrated_seen, calibrated_unseen


def choose_gamma(model, features, index, semantics, seen_rows, unseen_rows,
                 seen_classes, unseen_classes):
    labels = index.set_index("row").label
    seen_truth = labels.loc[seen_rows].to_numpy()
    unseen_truth = labels.loc[unseen_rows].to_numpy()
    seen_scores = score_rows(model, features, seen_rows, semantics)
    unseen_scores = score_rows(model, features, unseen_rows, semantics)
    values = []
    for gamma in GAMMAS:
        _, _, harmonic, _, _ = calibrated_metrics(
            seen_scores, seen_truth, unseen_scores, unseen_truth,
            seen_classes, unseen_classes, gamma)
        values.append((harmonic, -gamma, gamma))
    return max(values)[2]


def run_one(root, cache, protocol, split_id, source, geometry, seed, epochs=30):
    features, index, manifest = load_cache(cache)
    if manifest.get("dataset") != "rssdivcs":
        raise ValueError("RSSDIVCS cache with an explicit dataset manifest is required")
    split = rssdivcs_split(root, protocol, split_id)
    validate_official_split(index, split)
    names, semantics, semantic_path = load_semantics(root, protocol, source)
    cached_names = index.sort_values("label").drop_duplicates("label").class_name.tolist()
    if names != split["all_classes"] or names != cached_names:
        raise ValueError("Class ordering differs between cache, split, and semantics")
    tag = f"p{protocol}_split{split_id}_{source}_{geometry}_seed{seed}"
    folder = ROOT / "runs" / "semantic" / tag
    folder.mkdir(parents=True, exist_ok=True)
    spec = {"protocol": protocol, "split_id": split_id, "source": source,
            "geometry": geometry, "seed": seed, "epochs": epochs, **GEOMETRIES[geometry]}
    provenance = fingerprint({"spec": spec, "cache": manifest["index_hash"],
                              "semantics": [str(semantic_path.name), list(semantics.shape),
                                            float(semantics.sum())],
                              "implementation": Path(__file__).read_text()})
    status_path = folder / "status.json"
    if status_path.exists():
        old = read_json(status_path)
        if old["provenance"] != provenance:
            raise ValueError(f"Incompatible run at {folder}")
        return old
    start = time.perf_counter()
    meta_train, val_seen, val_unseen, pseudo_seen, pseudo_unseen = pseudo_validation(
        index, split["train_gzsl_loc"], split["seen_class_ids"], split_id)
    validation_model, validation_history = train_model(
        features, index, semantics, meta_train, pseudo_seen, geometry, seed, max(10, epochs // 2))
    gamma = choose_gamma(validation_model, features, index, semantics, val_seen, val_unseen,
                         pseudo_seen, pseudo_unseen)
    del validation_model
    model, history = train_model(features, index, semantics, split["train_gzsl_loc"],
                                 split["seen_class_ids"], geometry, seed, epochs)
    labels = index.set_index("row").label
    seen_truth = labels.loc[split["test_seen_loc"]].to_numpy()
    unseen_truth = labels.loc[split["test_unseen_loc"]].to_numpy()
    seen_scores = score_rows(model, features, split["test_seen_loc"], semantics)
    unseen_scores = score_rows(model, features, split["test_unseen_loc"], semantics)
    zsl_prediction = unseen_scores[:, split["unseen_class_ids"]].argmax(1)
    zsl_prediction = split["unseen_class_ids"][zsl_prediction]
    zsl = per_class_accuracy(unseen_truth, zsl_prediction, split["unseen_class_ids"])
    seen_acc, unseen_acc, harmonic, calibrated_seen, calibrated_unseen = calibrated_metrics(
        seen_scores, seen_truth, unseen_scores, unseen_truth,
        split["seen_class_ids"], split["unseen_class_ids"], gamma)
    combined_truth = np.concatenate([seen_truth, unseen_truth])
    combined = np.concatenate([calibrated_seen, calibrated_unseen])
    ranking = np.argsort(-combined, axis=1, kind="stable")
    retrieval = class_ranking_metrics(combined_truth, ranking)
    torch.save({"state_dict": model.cpu().state_dict(), "spec": spec,
                "provenance": provenance, "gamma": gamma}, folder / "model.pt")
    pd.DataFrame(validation_history).to_csv(folder / "validation_epochs.csv", index=False)
    pd.DataFrame(history).to_csv(folder / "epochs.csv", index=False)
    status = {"status": "complete", "provenance": provenance, **spec, "gamma": gamma,
              "zsl_unseen_accuracy": zsl, "gzsl_seen_accuracy": seen_acc,
              "gzsl_unseen_accuracy": unseen_acc, "gzsl_harmonic": harmonic,
              **retrieval, "final_clip_fraction": history[-1]["clip_fraction"],
              "total_seconds": time.perf_counter() - start}
    write_json(status_path, status)
    return status


def summarize():
    records = [read_json(path) for path in sorted((ROOT / "runs" / "semantic").glob("*/status.json"))]
    records = [row for row in records if row.get("status") == "complete"]
    if not records:
        raise RuntimeError("No completed semantic runs")
    frame = pd.DataFrame(records)
    out = ROOT / "results" / "semantic"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "runs.csv", index=False)
    metrics = ["zsl_unseen_accuracy", "gzsl_seen_accuracy", "gzsl_unseen_accuracy",
               "gzsl_harmonic", "semantic_recall@1", "semantic_recall@5", "mrr", "mean_rank"]
    split_means = frame.groupby(["protocol", "source", "geometry", "split_id"], as_index=False)[metrics].mean()
    split_means.groupby(["protocol", "source", "geometry"])[metrics].agg(["mean", "std"]).to_csv(
        out / "summary.csv")
    intervals = []
    for (protocol, source), group in frame.groupby(["protocol", "source"]):
        for metric in ["zsl_unseen_accuracy", "gzsl_harmonic", "mrr"]:
            for baseline in ["cosine", "flat"]:
                result = paired_bootstrap_interval(group, metric, baseline, "hyperbolic")
                intervals.append({"protocol": protocol, "source": source, "metric": metric,
                                  "comparison": f"hyperbolic-minus-{baseline}", **result})
    pd.DataFrame(intervals).to_csv(out / "paired_intervals.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", help="RSSDIVCS root; alternatively set RSSDIVCS_ROOT")
    parser.add_argument("--cache", default=str(ROOT / "cache" / "rssdivcs"))
    parser.add_argument("--protocol", type=int, choices=[43, 52, 61], default=52)
    parser.add_argument("--split-id", type=int, choices=range(10))
    parser.add_argument("--source", choices=["clip", "rskg"])
    parser.add_argument("--geometry", choices=list(GEOMETRIES))
    parser.add_argument("--seed", type=int, choices=range(3), default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if not args.summarize_only:
        root = resolve_root("rssdivcs", args.root)
        splits = [args.split_id] if args.split_id is not None else range(10)
        sources = [args.source] if args.source else ["clip", "rskg"]
        geometries = [args.geometry] if args.geometry else GEOMETRIES
        for split_id in splits:
            for source in sources:
                for geometry in geometries:
                    result = run_one(root, args.cache, args.protocol, split_id, source,
                                     geometry, args.seed, args.epochs)
                    print(args.protocol, split_id, source, geometry,
                          result["zsl_unseen_accuracy"], result["gzsl_harmonic"], flush=True)
    summarize()


if __name__ == "__main__":
    main()
