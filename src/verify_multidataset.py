"""Verify completeness, uniqueness, and finiteness of multi-dataset ledgers."""
import argparse
from itertools import product

import numpy as np
import pandas as pd

from .common import ROOT, write_json


GEOMETRIES = {"cosine", "flat", "hyperbolic"}


def _finite(frame, columns, name):
    missing = [column for column in columns if column not in frame]
    if missing:
        raise AssertionError(f"{name} missing metrics: {missing}")
    if not np.isfinite(frame[columns].to_numpy(dtype=float)).all():
        raise AssertionError(f"{name} contains nonfinite metrics")


def verify_visual():
    frame = pd.read_csv(ROOT / "results" / "visual" / "aid" / "runs.csv")
    keys = ["train_fraction", "split_id", "seed", "geometry"]
    expected = set(product([.2, .5], range(5), range(3), GEOMETRIES))
    actual = set(map(tuple, frame[keys].itertuples(index=False, name=None)))
    if actual != expected or frame.duplicated(keys).any():
        raise AssertionError(f"AID matrix mismatch: expected {len(expected)}, found {len(actual)}")
    if not frame.status.eq("complete").all():
        raise AssertionError("AID contains an incomplete run")
    _finite(frame, ["top1", "macro_accuracy", "map", "precision@10", "recall@10"], "AID")
    return len(frame)


def verify_transfer():
    frame = pd.read_csv(ROOT / "results" / "transfer" / "runs.csv")
    keys = ["source", "target", "split_id", "seed", "geometry"]
    expected = set()
    for source, target in [("aid", "nwpu"), ("nwpu", "aid")]:
        expected |= set(product([source], [target], range(5), range(3), GEOMETRIES))
    actual = set(map(tuple, frame[keys].itertuples(index=False, name=None)))
    if actual != expected or frame.duplicated(keys).any():
        raise AssertionError(f"Transfer matrix mismatch: expected {len(expected)}, found {len(actual)}")
    if frame.target_tuning.astype(str).str.lower().isin(["true", "1"]).any():
        raise AssertionError("Transfer ledger claims target tuning")
    _finite(frame, ["target_top1", "target_macro_accuracy"], "transfer")
    mapping = pd.read_csv(ROOT / "results" / "transfer" / "shared_classes.csv")
    if len(mapping) != 17 or mapping.canonical.duplicated().any():
        raise AssertionError("Shared-class mapping must contain 17 unique canonical labels")
    return len(frame)


def verify_semantic(protocols, require_extra_seeds):
    frame = pd.read_csv(ROOT / "results" / "semantic" / "runs.csv")
    frame = frame[frame.protocol.isin(protocols)]
    keys = ["protocol", "split_id", "source", "geometry", "seed"]
    expected = set(product(protocols, range(10), ["clip", "rskg"], GEOMETRIES, [0]))
    if require_extra_seeds and 52 in protocols:
        expected |= set(product([52], [0], ["clip", "rskg"], GEOMETRIES, [1, 2]))
    actual = set(map(tuple, frame[keys].itertuples(index=False, name=None)))
    if actual != expected or frame.duplicated(keys).any():
        missing = expected - actual
        extra = actual - expected
        raise AssertionError(f"Semantic matrix mismatch: missing={len(missing)} extra={len(extra)}")
    if not frame.status.eq("complete").all():
        raise AssertionError("Semantic ledger contains an incomplete run")
    _finite(frame, ["zsl_unseen_accuracy", "gzsl_seen_accuracy", "gzsl_unseen_accuracy",
                    "gzsl_harmonic", "semantic_recall@1", "semantic_recall@5",
                    "mrr", "mean_rank"], "semantic")
    return len(frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocols", type=int, nargs="+", default=[52], choices=[43, 52, 61])
    parser.add_argument("--require-extra-seeds", action="store_true")
    args = parser.parse_args()
    result = {
        "status": "verified",
        "aid_runs": verify_visual(),
        "transfer_runs": verify_transfer(),
        "semantic_runs": verify_semantic(args.protocols, args.require_extra_seeds),
        "semantic_protocols": args.protocols,
        "extra_primary_seeds_required": args.require_extra_seeds,
        "taxonomy_status": "provisional_human_verification_required",
    }
    write_json(ROOT / "results" / "multidataset_verification.json", result)
    print(result)


if __name__ == "__main__":
    main()
