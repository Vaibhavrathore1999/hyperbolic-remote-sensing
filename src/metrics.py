"""Explicit taxonomy and retrieval definitions; no guessed hierarchy."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .common import read_json


class Taxonomy:
    def __init__(self, document, classes, allow_provisional=False):
        verified = document.get("human_verified") and document.get("status") == "verified"
        provisional = allow_provisional and document.get("allow_provisional_experiments")
        if not (verified or provisional):
            raise ValueError("Taxonomy requires human verification, or explicit provisional-experiment opt-in")
        if not all(document.get("source", {}).get(k) for k in ["citation", "url", "location"]):
            raise ValueError("Taxonomy source citation, URL, and exact location are required")
        self.root = document["root"]
        self.parent = {n["id"]: n["parent"] for n in document["nodes"]}
        if len(self.parent) != len(document["nodes"]):
            raise ValueError("Duplicate taxonomy node")
        if self.root not in self.parent or self.parent[self.root] is not None:
            raise ValueError("Invalid root")
        for node in self.parent:
            current, seen = node, set()
            while current != self.root:
                if current in seen or current not in self.parent or current is None:
                    raise ValueError("Every node must connect to the root without cycles")
                seen.add(current)
                current = self.parent[current]
        mapping = document["class_to_leaf"]
        if set(mapping) != set(classes) or len(set(mapping.values())) != len(classes):
            raise ValueError("Taxonomy must map every class to one distinct leaf")
        leaves = set(self.parent) - set(self.parent.values())
        if leaves != set(mapping.values()):
            raise ValueError("Taxonomy contains unmapped or invalid leaves")
        self.paths = []
        for name in classes:
            current, chain = mapping[name], []
            if current in set(self.parent.values()):
                raise ValueError("Class mapped to a non-leaf")
            while current is not None:
                if current in chain or current not in self.parent:
                    raise ValueError("Cycle or missing node in taxonomy")
                chain.append(current)
                current = self.parent[current]
            if chain[-1] != self.root:
                raise ValueError("Disconnected taxonomy")
            self.paths.append(list(reversed(chain))[1:])
        lengths = {len(p) for p in self.paths}
        expected = document.get("expected_non_root_levels", 3)
        if lengths != {expected}:
            raise ValueError(f"Expected exactly {expected} non-root taxonomy levels")
        self.distances = np.zeros((len(classes), len(classes)), dtype=float)
        self.parent_match = np.zeros_like(self.distances, dtype=bool)
        for i, p in enumerate(self.paths):
            for j, q in enumerate(self.paths):
                self.distances[i,j] = len(set(p) ^ set(q))
                self.parent_match[i,j] = p[-2] == q[-2]


def load_taxonomy(path, classes, allow_provisional=False):
    data = read_json(path)
    if not data.get("human_verified") or data.get("status") != "verified":
        if allow_provisional and data.get("allow_provisional_experiments"):
            warnings.warn("PROVISIONAL HIERARCHY: published author-defined grouping; user verification pending.")
            return Taxonomy(data, classes, allow_provisional=True)
        warnings.warn("HIERARCHY UNAVAILABLE: a human must verify the taxonomy and its cited source.")
        return None
    return Taxonomy(data, classes)


def classification_metrics(y, prediction, taxonomy=None):
    y, prediction = np.asarray(y), np.asarray(prediction)
    out = {"top1": float(np.mean(y == prediction))}
    if taxonomy is None:
        return out
    ps, rs, fs = [], [], []
    for a, b in zip(y, prediction):
        truth, pred = set(taxonomy.paths[a]), set(taxonomy.paths[b])
        precision, recall = len(truth & pred) / len(pred), len(truth & pred) / len(truth)
        ps.append(precision)
        rs.append(recall)
        fs.append(2*precision*recall/(precision+recall) if precision+recall else 0.)
    out.update(hierarchical_precision=np.mean(ps), hierarchical_recall=np.mean(rs),
               hierarchical_f1=np.mean(fs), tree_distance=taxonomy.distances[y,prediction].mean())
    paths = np.asarray(taxonomy.paths)
    for level in range(paths.shape[1]):
        out[f"level_{level+1}_accuracy"] = float(np.mean(paths[y,level] == paths[prediction,level]))
    return out


def retrieval_metrics(query_labels, gallery_labels, top_indices, ks=(1,5,10), taxonomy=None):
    query_labels, gallery_labels = np.asarray(query_labels), np.asarray(gallery_labels)
    found = gallery_labels[np.asarray(top_indices)]
    relevant = found == query_labels[:,None]
    counts = np.bincount(gallery_labels, minlength=max(query_labels.max(), gallery_labels.max()) + 1)[query_labels]
    if (counts == 0).any():
        raise ValueError("Every query must have a relevant gallery image")
    out = {}
    for k in ks:
        if k > found.shape[1]:
            raise ValueError("k exceeds returned neighbors")
        out[f"recall@{k}"] = float((relevant[:,:k].sum(1) / counts).mean())
        out[f"hit@{k}"] = float(relevant[:,:k].any(1).mean())
        if taxonomy is not None:
            out[f"tree_distance@{k}"] = float(taxonomy.distances[query_labels[:,None],found[:,:k]].mean())
            out[f"parent_precision@{k}"] = float(taxonomy.parent_match[query_labels[:,None],found[:,:k]].mean())
    return out


@torch.no_grad()
def exact_neighbors(head, queries, gallery, k=10, query_chunk=128, gallery_chunk=1024):
    """Streaming exact top-k. Caller enforces disjoint query/gallery image IDs."""
    if len(gallery) < k:
        raise ValueError("Gallery smaller than k")
    result = []
    for i in range(0, len(queries), query_chunk):
        q = queries[i:i+query_chunk]
        best_scores = q.new_empty((len(q), 0))
        best_ids = torch.empty((len(q), 0), dtype=torch.long, device=q.device)
        for j in range(0, len(gallery), gallery_chunk):
            scores = head.similarity(q, gallery[j:j+gallery_chunk])
            ids = torch.arange(j, j+scores.shape[1], device=q.device).expand(len(q), -1)
            scores, ids = torch.cat([best_scores, scores],1), torch.cat([best_ids, ids],1)
            # Stable sort makes ties deterministic: prior chunks and lower row IDs win.
            chosen = scores.argsort(dim=1, descending=True, stable=True)[:,:k]
            best_scores, best_ids = scores.gather(1,chosen), ids.gather(1,chosen)
        result.append(best_ids.cpu().numpy())
    return np.concatenate(result)


def radius_depth_correlation(radii, taxonomy):
    if taxonomy is None:
        return float("nan"), "unavailable_taxonomy"
    depth = np.array([len(p) for p in taxonomy.paths])
    if np.ptp(depth) == 0:
        return float("nan"), "undefined_constant_leaf_depth"
    if np.ptp(radii) == 0:
        return float("nan"), "undefined_constant_radius"
    # Spearman = Pearson correlation of average ranks; no extra scipy API needed.
    return float(pd.Series(radii).rank().corr(pd.Series(depth).rank())), "ok"
