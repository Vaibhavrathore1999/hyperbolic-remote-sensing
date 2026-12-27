"""Ten-split experiments with an equal search for every tuned head: EuroSAT SAR and AID. Protocol: results/revision/README.md.

python -m src.case_study1_confirm train {sar,aid} --gpu 0 [--splits ...]
python -m src.case_study1_confirm summarize
"""
import argparse, itertools, time
import numpy as np, pandas as pd, torch
from scipy.stats import t as student
from .common import ROOT, read_json
from .datasets import stratified_split
from .eurosat_case_study import BASE, CONDITIONS, fit, load, predict
from .extensions import subset_rows

GEO = lambda a, b, n: [float(v) for v in np.geomspace(a, b, n)]
P2 = lambda a, b: [2. ** k for k in range(a, b + 1)]
def grid(cs, rs, ss):
    return ([dict(family="cosine", c=0., r=0., scale=1.)] + [dict(family="cosine_scaled", c=0., r=0., scale=s) for s in GEO(1, 256, 96)]
            + [dict(family="flat", c=0., r=r, scale=s) for r in P2(-3, 4) for s in GEO(1, 64, 12)]
            + [dict(family="hyperbolic", c=c, r=r, scale=s) for c, r, s in itertools.product(cs, rs, ss)])
SETUP = {"sar": dict(configs=grid((.3, 1., 3., 10.), (.25, .5, 1., 2.), P2(1, 6)), splits=range(5, 15), head=420, level=.975),
         "aid": dict(configs=grid((.03, .1, .3, 1.), (1., 2., 4., 8.), P2(0, 5)), splits=range(10), head=132, level=.95)}
RUNS = BASE / "case_study1_confirm/runs"; RESULTS = ROOT / "results/revision/E5c_E8_confirm"


def tail_rows(labels, head, tail=8, seed=2026):
    """extensions.longtail_rows with a chosen head count; refuses a class that is too small."""
    y = labels.cpu().numpy(); rng = np.random.default_rng(seed); classes = rng.permutation(np.unique(y))
    counts = np.rint(head * (head / tail) ** (-np.arange(len(classes)) / (len(classes) - 1))).astype(int); out = []
    for k, n in zip(classes, counts):
        rows = np.flatnonzero(y == k); assert len(rows) >= n, (k, len(rows), n); out.extend(rng.permutation(rows)[:n].tolist())
    return np.asarray(sorted(out))


def data(kind, device):
    if kind == "sar": return load("sar", device)
    cache = ROOT / "cache/aid"; meta = read_json(cache / "manifest.json"); x = np.load(cache / "features.npy"); index = pd.read_csv(cache / "index.csv")
    assert meta["complete"] and list(x.shape) == meta["shape"] and len(x) == len(index) == 10000 and (index.row == np.arange(len(x))).all() and np.isfinite(x).all()
    return torch.from_numpy(x).to(device), index


def train(kind, gpu, splits):
    s = SETUP[kind]; configs = s["configs"]; device = torch.device(f"cuda:{gpu}" if gpu >= 0 else "cpu"); RUNS.mkdir(parents=True, exist_ok=True)
    if gpu >= 0: torch.cuda.set_per_process_memory_fraction(9 * 2**30 / torch.cuda.get_device_properties(device).total_memory, device)
    x, index = data(kind, device); y = torch.tensor(index.label.to_numpy(), device=device); classes = int(index.label.nunique())
    for split, condition, seed in itertools.product(splits or s["splits"], CONDITIONS, range(3)):
        path = RUNS / f"{kind}_{condition}_split{split}_seed{seed}.csv"
        if path.exists(): continue
        t0 = time.time(); ids = {k: torch.tensor(v, device=device) for k, v in stratified_split(index, 20_000 + split, .8, .25).items()}; tr = ids["train"]
        if condition == "lowshot42": tr = tr[torch.tensor(subset_rows(y[tr], 42), device=device)]
        if condition == "longtail50": tr = tr[torch.tensor(tail_rows(y[tr], s["head"]), device=device)]
        model, clip = fit(x[tr], y[tr], configs, seed, classes); pv, pt = predict(model, x[ids["val"]]), predict(model, x[ids["test"]]); yv, yt = y[ids["val"]], y[ids["test"]]
        rec = torch.stack([(pt[:, yt == k] == k).double().mean(1) for k in range(classes)]).mean(0).cpu().numpy()
        out = pd.DataFrame([dict(sensor=kind, condition=condition.replace("50", ""), split=split, seed=seed, **c) for c in configs])
        out["train_images"] = len(tr); out["clip_fraction"] = clip; out["val_top1"] = (pv == yv).double().mean(1).cpu().numpy()
        out["test_top1"] = (pt == yt).double().mean(1).cpu().numpy(); out["test_macro"] = rec
        tmp = path.with_suffix(".tmp"); out.to_csv(tmp, index=False); tmp.rename(path); print(path.stem, len(tr), f"{time.time() - t0:.1f}s", flush=True)


def summarize():
    d = pd.concat([pd.read_csv(p) for p in sorted(RUNS.glob("*.csv"))], ignore_index=True); RESULTS.mkdir(parents=True, exist_ok=True)
    key, cfg = ["sensor", "condition", "split", "family"], ["c", "r", "scale"]
    m = d.groupby(key + cfg).agg(val=("val_top1", "mean"), test_top1=("test_top1", "mean"), test_macro=("test_macro", "mean"), clip=("clip_fraction", "mean"), n=("seed", "nunique")).reset_index()
    assert (m.n == 3).all()
    best = m.sort_values("val", ascending=False, kind="stable").groupby(key).head(1).sort_values(key); best["radius_limit"] = np.sqrt(best.c) * best.r
    for v in cfg:  # selections sitting on the edge of the searched range
        g = m.groupby(["sensor", "family"])[v].agg(["min", "max"]).reindex(pd.MultiIndex.from_frame(best[["sensor", "family"]]))
        lo, hi = g["min"].to_numpy(), g["max"].to_numpy(); best[f"{v}_edge"] = np.where(lo == hi, "", np.where(best[v] == lo, "low", np.where(best[v] == hi, "high", "")))
    best.to_csv(RESULTS / "selected_by_split.csv", index=False); m.groupby(["sensor", "condition", "family"] + cfg)[["val", "clip"]].mean().reset_index().to_csv(RESULTS / "validation_grid.csv", index=False)
    rows = []
    for (s, c), g in best.groupby(["sensor", "condition"]):
        assert set(g.split) == set(SETUP[s]["splits"]), (s, c, sorted(set(g.split)))
        for metric in ("test_top1", "test_macro"):
            t = g.pivot(index="split", columns="family", values=metric) * 100; row = dict(sensor=s, condition=c, metric=metric, splits=len(t), **t.mean().round(2))
            level = SETUP[s]["level"]; q = student.ppf((1 + level) / 2, len(t) - 1)
            for b in ("flat", "cosine_scaled", "cosine"):
                v = t["hyperbolic"] - t[b]; h = q * v.std(ddof=1) / len(v) ** .5; row[f"H-{b}"] = f"{v.mean():+.2f} [{v.mean() - h:+.2f}, {v.mean() + h:+.2f}]"
            v = t["hyperbolic"] - t["flat"]; rows.append(dict(row, interval=level, splits_H_above_flat=int((v > 0).sum())))
    out = pd.DataFrame(rows); out.to_csv(RESULTS / "summary.csv", index=False); print(out.to_string(index=False))
    print(best[best.family != "cosine"].groupby(["sensor", "condition", "family"])[["c_edge", "r_edge", "scale_edge"]].agg(lambda v: f"low {(v == 'low').sum()} high {(v == 'high').sum()}").to_string())


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("action", choices=["train", "summarize"]); a.add_argument("kind", nargs="?", choices=list(SETUP)); a.add_argument("--gpu", type=int, default=0, help="-1 for CPU")
    a.add_argument("--splits", type=int, nargs="+"); a = a.parse_args()
    train(a.kind, a.gpu, a.splits) if a.action == "train" else summarize()
