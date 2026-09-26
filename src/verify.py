"""Audit computed artifacts and run the independent synthetic correctness tests."""
import argparse
import io
import unittest

import nbformat
import numpy as np
import pandas as pd
import torch

from .common import ROOT, config, seed_all, write_json
from .experiment import build_head, predict, run_id, specifications
from .features import load_cache
from .metrics import retrieval_metrics


def audit(mode):
    cfg = config()
    x,index,meta = load_cache()
    result = ROOT / "results" / mode
    assert index.path.is_unique
    assert index.row.is_unique
    assert index.label.nunique() == 45
    assert set(index.split) == {"train","val","test"}
    expected_split = {"train":18900,"val":6300,"test":6300}
    if len(index) == 31500:
        assert index.groupby("split").size().to_dict() == expected_split
    view = index[index.quick] if mode == "quick" else index
    ids = {s:view.loc[view.split.eq(s),"row"].to_numpy() for s in ["train","val","test"]}
    assert not set(ids["train"]) & set(ids["test"])
    runs = pd.read_csv(result / "runs.csv")
    assert set(runs.run_id) == {run_id(s) for s in specifications(mode,cfg)}
    for record in runs.to_dict("records"):
        folder = ROOT / "runs" / mode / record["run_id"]
        assert (folder / "status.json").exists()
        if record["status"] == "complete":
            epochs = pd.read_csv(folder / "epochs.csv")
            assert len(epochs) == cfg[f"{mode}_epochs"]
            assert np.isfinite(epochs.select_dtypes("number").to_numpy()).all()
            assert epochs.train_clip_fraction.between(0,1).all()
            assert (folder / "head.pt").exists()
        else:
            assert (folder / "failure.txt").exists()
    tests = pd.read_csv(result / "test_by_seed.csv")
    summaries = pd.read_csv(result / "test_summary.csv")
    gallery_labels = index.set_index("row").loc[ids["train"],"label"].to_numpy()
    query_labels = index.set_index("row").loc[ids["test"],"label"].to_numpy()
    gallery_map = {int(row):i for i,row in enumerate(ids["train"])}
    repeatability = []
    for record in tests.to_dict("records"):
        if record["evaluation_status"] != "complete":
            continue
        name = record["run_id"]
        predictions = pd.read_csv(result / f"predictions_{name}.csv")
        np.testing.assert_array_equal(predictions.row,ids["test"])
        np.testing.assert_array_equal(predictions.truth,query_labels)
        assert np.isclose((predictions.prediction == predictions.truth).mean(),record["top1"])
        neighbors = pd.read_csv(result / f"neighbors_{name}.csv")
        np.testing.assert_array_equal(neighbors.query_row,ids["test"])
        rows = neighbors.drop(columns="query_row").to_numpy()
        assert all(len(set(row)) == len(row) for row in rows)
        assert set(rows.ravel()).issubset(gallery_map)
        indices = np.vectorize(gallery_map.__getitem__)(rows)
        calculated = retrieval_metrics(query_labels,gallery_labels,indices,cfg["retrieval_k"])
        for metric,value in calculated.items():
            assert np.isclose(record[metric],value), metric
        # Replay a small fixed batch twice from every selected checkpoint on CPU.
        seed_all(record["seed"])
        artifact = torch.load(ROOT / "runs" / mode / name / "head.pt",map_location="cpu",weights_only=True)
        head = build_head(artifact["spec"],cfg,x.shape[1],45)
        head.load_state_dict(artifact["state_dict"])
        head.eval()
        batch = torch.from_numpy(np.array(x[ids["test"][:64]]))
        p1,_ = predict(head,batch)
        p2,_ = predict(head,batch)
        np.testing.assert_array_equal(p1,p2)
        np.testing.assert_array_equal(p1,predictions.prediction.to_numpy()[:64])
        repeatability.append(name)
    for record in summaries.to_dict("records"):
        values = tests.loc[(tests.geometry == record["geometry"]) & (tests.evaluation_status == "complete"),record["metric"]].dropna()
        assert len(values) == record["n"]
        if len(values):
            assert np.isclose(values.mean(),record["mean"])
        if len(values)>1:
            assert np.isclose(values.std(ddof=1),record["std"])
    pdfs = list((ROOT / "figures" / mode).glob("*.pdf"))
    matched_path = result / "matched/test_by_seed.csv"
    if matched_path.exists():
        matched = pd.read_csv(matched_path)
        assert len(matched) == 6 and matched.dim.nunique() == 1
        assert matched.evaluation_status.eq("complete").all()
        for record in matched.to_dict("records"):
            prediction = pd.read_csv(result / "matched" / f"predictions_{record['run_id']}.csv")
            np.testing.assert_array_equal(prediction.row,ids["test"])
            assert np.isclose((prediction.prediction == query_labels).mean(),record["top1"])
            neighbors = pd.read_csv(result / "matched" / f"neighbors_{record['run_id']}.csv")
            np.testing.assert_array_equal(neighbors.query_row,ids["test"])
            indices = np.vectorize(gallery_map.__getitem__)(neighbors.drop(columns="query_row").to_numpy())
            calculated = retrieval_metrics(query_labels,gallery_labels,indices,cfg["retrieval_k"])
            for metric,value in calculated.items():
                assert np.isclose(record[metric],value)
    assert len(pdfs) >= 6
    for path in pdfs:
        with path.open("rb") as stream:
            assert stream.read(5) == b"%PDF-"
    return dict(mode=mode,feature_rows=len(index),planned_runs=len(runs),training_failures=int((runs.status != "complete").sum()),
                test_evaluation_failures=int((tests.evaluation_status != "complete").sum()),
                checkpoint_repeatability_verified=repeatability,figure_pdfs=len(pdfs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=["quick","full"],default="full")
    args = parser.parse_args()
    log = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    outcome = unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    print(log.getvalue())
    report = dict(unit_tests_run=outcome.testsRun,unit_test_failures=len(outcome.failures),unit_test_errors=len(outcome.errors))
    try:
        if not outcome.wasSuccessful():
            raise AssertionError("Unit tests failed")
        report.update(audit(args.mode))
        notebook = nbformat.read(ROOT / "notebooks/01_frozen_features_curved_heads.ipynb",as_version=4)
        nbformat.validate(notebook)
        cells = [c for c in notebook.cells if c.cell_type == "code"]
        assert all(c.execution_count is not None for c in cells)
        assert not any(o.output_type == "error" for c in cells for o in c.outputs)
        report.update(status="passed",executed_notebook_code_cells=len(cells))
    except Exception as exc:
        report.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(ROOT / "results" / args.mode / "verification.json",report)
        (ROOT / "results" / args.mode / "verification_tests.txt").write_text(log.getvalue())
    print(report)


if __name__ == "__main__":
    main()
