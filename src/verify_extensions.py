"""Verify that every preregistered extension artifact is complete and coherent."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from .common import ROOT, write_json


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_rows(path, expected, keys=None):
    frame = pd.read_csv(path)
    if len(frame) != expected:
        raise AssertionError(f"{path}: expected {expected} rows, found {len(frame)}")
    if keys and frame.duplicated(keys).any():
        raise AssertionError(f"{path}: duplicate run keys")
    if "status" in frame and set(frame.status) != {"complete"}:
        raise AssertionError(f"{path}: non-complete status present")
    return frame


def main():
    base = ROOT / "results/extensions"
    files = {
        "hierarchy_leaf": base/"01_hierarchy/leaf_only_by_seed.csv",
        "hierarchy_joint": base/"01_hierarchy/joint_by_seed.csv",
        "lowshot": base/"02_lowshot/by_seed.csv",
        "ablation": base/"03_ablation/validation_by_seed.csv",
        "ablation_test": base/"03_ablation/selected_test_by_seed.csv",
        "longtail": base/"04_longtail/by_seed.csv",
        "synthetic": base/"05_synthetic/by_seed.csv",
    }
    require_rows(files["hierarchy_leaf"],6,["geometry","seed"])
    require_rows(files["hierarchy_joint"],6,["geometry","seed"])
    require_rows(files["lowshot"],24,["shot","geometry","seed"])
    ablation=require_rows(files["ablation"],90,["geometry","curvature","clip_norm","seed"])
    require_rows(files["ablation_test"],6,["geometry","curvature","clip_norm","seed"])
    require_rows(files["longtail"],18,["imbalance","geometry","seed"])
    require_rows(files["synthetic"],6,["geometry","seed"])
    if len(ablation[ablation.geometry.eq("hyperbolic")]) != 75 or len(ablation[ablation.geometry.eq("flat")]) != 15:
        raise AssertionError("Ablation geometry counts are incomplete")
    selected=pd.read_csv(base/"03_ablation/selected.csv").sort_values("geometry")
    got=[(r.geometry,float(r.curvature),float(r.clip_norm)) for r in selected.itertuples()]
    if got != [("flat",0.,4.),("hyperbolic",.01,4.)]:
        raise AssertionError(f"Unexpected validation selection: {got}")
    taxonomy=json.loads((ROOT/"configs/nwpu_taxonomy.json").read_text())
    if taxonomy.get("human_verified") or not taxonomy.get("allow_provisional_experiments") or len(taxonomy["class_to_leaf"]) != 45:
        raise AssertionError("Taxonomy gate or coverage changed")
    pdfs=sorted((ROOT/"figures/extensions").glob("*.pdf"))
    if len(pdfs) != 3 or any(p.read_bytes()[:4] != b"%PDF" for p in pdfs):
        raise AssertionError("Expected three valid extension PDFs")
    status_files=list((ROOT/"runs/extensions").glob("*/*/status.json"))
    statuses=[json.loads(p.read_text())["status"] for p in status_files]
    if len(statuses) != 138 or set(statuses) != {"complete"}:
        raise AssertionError(f"Expected 138 complete image-run statuses, got {len(statuses)} and {set(statuses)}")
    report={"status":"verified","image_training_runs":138,"existing_checkpoint_evaluations":6,
            "synthetic_fits":6,"failed_runs":0,"taxonomy_human_verified":False,
            "selected":{"flat":{"curvature":0.,"clip_norm":4.},"hyperbolic":{"curvature":.01,"clip_norm":4.}},
            "pdfs":[p.name for p in pdfs],"source_hashes":{name:sha256(path) for name,path in files.items()}}
    write_json(base/"verification.json",report)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
