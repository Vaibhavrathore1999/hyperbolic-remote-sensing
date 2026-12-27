"""How far from flat are the trained hyperbolic heads?

For each saved checkpoint, keep every parameter fixed and replace only the
exponential map and Poincare distance by their c -> 0 limit, 2 * ||u - v||.
Report sqrt(c) * tangent norm, distance distortion, and changed predictions.
"""
from pathlib import Path
import numpy as np, pandas as pd, torch
from .common import ROOT
from .geometry import clip_tangent, poincare_pairwise
import geoopt

torch.set_num_threads(4)
OUT = ROOT / "results/revision/E2_dimensionless_radius"


def main():
    index = pd.read_csv(ROOT / "cache/nwpu/index.csv")
    rows = np.flatnonzero(index["split"].to_numpy() == "test")
    x = torch.from_numpy(np.load(ROOT / "cache/nwpu/features.npy", mmap_mode="r")[rows].copy()).float()
    y = torch.from_numpy(index["label"].to_numpy()[rows].copy())
    assert len(y) == 6300
    records = []
    for path in sorted((ROOT / "runs/extensions/03_ablation").glob("hyperbolic_*/head.pt")):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        s, state = saved["spec"], saved["state_dict"]
        c, r = state["fixed_c"], s["clip_norm"]
        z = x @ state["projection.weight"].T + state["projection.bias"]
        u, clipped = clip_tangent(z, r)
        p, _ = clip_tangent(state["prototypes"], r)
        expmap = geoopt.manifolds.stereographic.math.expmap0
        hyper = poincare_pairwise(expmap(u, k=-c), expmap(p, k=-c), c)
        flat = 2 * torch.cdist(u.double(), p.double()).float()
        ratio = hyper / flat
        ph, pf = hyper.argmin(1), flat.argmin(1)
        rho = float(c) ** .5 * u.norm(dim=1)
        records.append(dict(curvature=s["curvature"], clip_norm=r, seed=s["seed"], clip_fraction=float(clipped),
                            dimensionless_radius_mean=float(rho.mean()), dimensionless_radius_max=float(rho.max()),
                            distance_ratio_mean=float(ratio.mean()), distance_ratio_max=float(ratio.max()),
                            top1_hyperbolic=float((ph == y).double().mean()), top1_flat_swap=float((pf == y).double().mean()),
                            prediction_agreement=float((ph == pf).double().mean())))
    frame = pd.DataFrame(records)
    assert len(frame) == 75, len(frame)
    old = pd.read_csv(ROOT / "results/extensions/03_ablation/selected_test_by_seed.csv")
    old = old[old.geometry == "hyperbolic"].set_index("seed").top1
    new = frame[(frame.curvature == .01) & (frame.clip_norm == 4)].set_index("seed").top1_hyperbolic
    assert np.allclose(old.sort_index(), new.sort_index(), atol=2e-4), (old, new)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "by_seed.csv", index=False)
    summary = frame.drop(columns="seed").groupby(["curvature", "clip_norm"]).mean().reset_index()
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False)); print("saved top-1 reproduced for the selected head")


if __name__ == "__main__":
    main()
