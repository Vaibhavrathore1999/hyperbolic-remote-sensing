"""Hand-checkable tests for the AID/RSSDIVCS tutorial extensions."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.benchmark_metrics import class_ranking_metrics, paired_bootstrap_interval, ranked_retrieval_metrics
from src.datasets import folder_inventory, shared_class_mapping, stratified_split
from src.semantic_case_study import SemanticGeometryModel


class MultiDatasetTests(unittest.TestCase):
    def test_folder_inventory_and_stratified_split(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ["a", "b"]:
                (root / name).mkdir()
                for row in range(10):
                    Image.new("RGB", (4, 4), (row, 0, 0)).save(root / name / f"{row}.png")
            records = folder_inventory(root, 2)
            index = pd.DataFrame(records)
            index.insert(0, "row", np.arange(len(index)))
            a = stratified_split(index, 7, .5)
            b = stratified_split(index, 7, .5)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])
            self.assertEqual({key: len(value) for key, value in a.items()},
                             {"train": 8, "val": 2, "test": 10})
            self.assertFalse(set(a["train"]) & set(a["test"]))

    def test_declared_shared_aliases(self):
        mapping = shared_class_mapping(
            ["airport", "harbor", "storage_tank", "forest"],
            ["Airport", "Port", "StorageTanks", "Church"])
        self.assertEqual(mapping.canonical.tolist(), ["airport", "harbor", "storagetank"])

    def test_retrieval_metrics(self):
        metrics = ranked_retrieval_metrics([0, 1], [0, 0, 1, 1], [[0, 2, 1, 3], [2, 0, 3, 1]], [1, 2])
        self.assertEqual(metrics["precision@1"], 1.)
        self.assertAlmostEqual(metrics["map"], 5/6)
        semantic = class_ranking_metrics([2, 0], [[2, 1, 0], [1, 0, 2]])
        self.assertEqual(semantic["semantic_recall@1"], .5)
        self.assertAlmostEqual(semantic["mrr"], .75)

    def test_paired_interval_averages_optimization_seeds(self):
        rows = []
        for split in range(3):
            for seed in range(2):
                rows.extend([
                    {"split_id": split, "seed": seed, "geometry": "flat", "score": .5},
                    {"split_id": split, "seed": seed, "geometry": "hyperbolic", "score": .6},
                ])
        result = paired_bootstrap_interval(pd.DataFrame(rows), "score", "flat", "hyperbolic", samples=100)
        self.assertAlmostEqual(result["mean_difference"], .1)
        self.assertEqual(result["splits"], 3)

    def test_semantic_geometries_are_matched_and_differentiable(self):
        states = []
        for geometry in ["cosine", "flat", "hyperbolic"]:
            torch.manual_seed(4)
            model = SemanticGeometryModel(8, 6, 4, geometry)
            logits, clipped = model.similarity(torch.randn(5, 8), torch.randn(3, 6))
            self.assertEqual(tuple(logits.shape), (5, 3))
            self.assertTrue(torch.isfinite(logits).all())
            self.assertTrue(torch.isfinite(clipped))
            torch.nn.functional.cross_entropy(logits, torch.arange(5) % 3).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters()))
            states.append((model.visual.weight.detach(), model.semantic.weight.detach()))
        for group in zip(*states):
            torch.testing.assert_close(group[0], group[1])
            torch.testing.assert_close(group[0], group[2])


if __name__ == "__main__":
    unittest.main()
