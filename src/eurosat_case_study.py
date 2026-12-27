"""Case Study 1 heads on EuroSAT multispectral and SAR features.

Protocol fixed before any EuroSAT result was read:
- 60/20/20 stratified split as in the paper, repeated for five split seeds, shared by both sensors.
- Conditions: full training set; 42 images per class; long tail with imbalance 50 (420 down to 8).
- Heads: cosine with scale 1 (the paper's baseline), cosine with swept scale, flat distance with swept r,
  hyperbolic with swept r and c. 128 dimensions, AdamW 1e-3, batch 512, 30 epochs, cosine schedule, seeds 0-2.
- For each sensor, condition, split and family, the setting with the best final-epoch validation top-1
  averaged over the three seeds is chosen. Only then is its test accuracy read.
- Primary contrast: hyperbolic minus flat, seeds averaged within split, paired over five splits.

All settings of one seed are trained together. Their losses are summed and AdamW acts elementwise, so each
head follows the trajectory it would follow alone (checked by `check`).
"""
import argparse, itertools, json, time
import numpy as np, pandas as pd, torch
from torch.nn import functional as F
from .common import ROOT, seed_all
from .datasets import stratified_split
from .eurosat_features import BASE
from .extensions import ExtendedHead, longtail_rows, subset_rows

RADII, CURVATURES, SCALES = (1., 2., 4., 8., 16.), (.01, .03, .1, .3, 1.), (4., 8., 16., 32., 64.)
CONFIGS = ([dict(family="cosine", c=0., r=0., scale=1.)] + [dict(family="cosine_scaled", c=0., r=0., scale=s) for s in SCALES]
           + [dict(family="flat", c=0., r=r, scale=1.) for r in RADII]
           + [dict(family="hyperbolic", c=c, r=r, scale=1.) for c, r in itertools.product(CURVATURES, RADII)])
# Follow-up, added AFTER reading the first EuroSAT results: every head gets a swept score scale, and c reaches 3.
FAIR = ([dict(family="cosine", c=0., r=0., scale=1.)] + [dict(family="cosine_scaled", c=0., r=0., scale=s) for s in (2., 4., 8., 16., 32., 64.)]
        + [dict(family="flat", c=0., r=r, scale=s) for r in (.5, 1., 2., 4., 8.) for s in (.5, 1., 2., 4., 8.)]
        + [dict(family="hyperbolic", c=c, r=r, scale=s) for c in (.1, .3, 1., 3.) for r in (1., 2., 4.) for s in (.5, 1., 2., 4., 8.)])
CONDITIONS, DIM, EPOCHS, BATCH = ("full", "lowshot42", "longtail50"), 128, 30, 512
RUNS = BASE / "eurosat/runs"; RESULTS = ROOT / "results/revision/E5_eurosat"
FAIR_RUNS = BASE / "eurosat/runs_scale_followup"; FAIR_RESULTS = ROOT / "results/revision/E5b_scale_followup"


class Stack(torch.nn.Module):
    def __init__(self, configs, seed, dim_in, classes, device):
        super().__init__()
        seed_all(seed); one = ExtendedHead(dim_in, DIM, classes, "flat"); k = len(configs)
        rep = lambda p: torch.nn.Parameter(p.detach()[None].repeat(k, *[1] * p.ndim).to(device))
        self.W, self.b, self.P = rep(one.projection.weight), rep(one.projection.bias), rep(one.prototypes)
        t = lambda key: torch.tensor([v[key] for v in configs], device=device)[:, None, None]
        self.c, self.r, self.s = t("c"), t("r"), t("scale")
        fam = [v["family"] for v in configs]
        self.groups = {g: torch.tensor([i for i, f in enumerate(fam) if f.startswith(g)], device=device) for g in ("cosine", "flat", "hyperbolic")}

    @staticmethod
    def clip(x, r):
        n = x.norm(dim=-1, keepdim=True)
        return x * (r / n.clamp_min(1e-12)).clamp(max=1), (n > r).float().mean((1, 2))

    def forward(self, x):
        z = torch.einsum("nd,kod->kno", x, self.W) + self.b[:, None]
        out = z.new_empty(len(z), len(x), self.P.shape[1]); clipped = z.new_zeros(len(z))
        for g, i in self.groups.items():
            if not len(i): continue
            u, p = z[i], self.P[i]
            if g == "cosine":
                v = F.normalize(u, dim=-1) @ F.normalize(p, dim=-1).transpose(1, 2)
            else:
                u, clipped[i] = self.clip(u, self.r[i]); p, _ = self.clip(p, self.r[i])
                u, p = u.double(), p.double()  # float32 cannot hold points this close to the boundary at large sqrt(c) * r
                if g == "hyperbolic":
                    q = self.c[i].double().sqrt()
                    u, p = [torch.tanh(q * a.norm(dim=-1, keepdim=True).clamp_min(1e-12)) * a / (q * a.norm(dim=-1, keepdim=True).clamp_min(1e-12)) for a in (u, p)]
                u2, p2 = u.square().sum(-1), p.square().sum(-1)
                gap = (u2[:, :, None] + p2[:, None] - 2 * u @ p.transpose(1, 2)).clamp_min(1e-24).sqrt()
                if g == "flat":
                    v = -2 * gap
                else:
                    c = self.c[i].double(); den = ((1 - c[..., 0] * u2).clamp_min(1e-15)[:, :, None] * (1 - c[..., 0] * p2).clamp_min(1e-15)[:, None]).sqrt()
                    v = -2 / c.sqrt() * torch.asinh(c.sqrt() * gap / den)
            out[i] = (self.s[i] * v).to(out.dtype)
        return out, clipped


def fit(x, y, configs, seed, classes, epochs=EPOCHS):
    model = Stack(configs, seed, x.shape[1], classes, x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        clip = 0
        for b in torch.randperm(len(x), generator=gen).to(x.device).split(BATCH):
            opt.zero_grad(set_to_none=True); s, f = model(x[b]); k = len(s)
            loss = F.cross_entropy(s.reshape(-1, classes), y[b].repeat(k), reduction="none").view(k, -1).mean(1)
            if not torch.isfinite(loss).all(): raise FloatingPointError("nonfinite loss")
            loss.sum().backward(); opt.step(); clip = clip + f.detach() * len(b)
        sched.step()
    return model, (clip / len(x)).cpu().numpy()


@torch.no_grad()
def predict(model, x):
    return torch.cat([model(b)[0].argmax(-1) for b in x.split(1024)], 1)


def load(kind, device):
    if kind == "nwpu":
        from .features import load_cache
        x, index, _ = load_cache()
        return torch.from_numpy(np.array(x)).to(device), index
    cache = BASE / "eurosat/features" / kind; index = pd.read_csv(cache / "index.csv")
    return torch.from_numpy(np.load(cache / "features.npy")).to(device), index


def train(kind, gpu, splits, configs=CONFIGS, runs=RUNS):
    device = torch.device(f"cuda:{gpu}"); torch.cuda.set_per_process_memory_fraction(6 * 2**30 / torch.cuda.get_device_properties(device).total_memory, device)
    x, index = load(kind, device); y = torch.tensor(index.label.to_numpy(), device=device); classes = int(index.label.nunique())
    runs.mkdir(parents=True, exist_ok=True)
    for split, condition, seed in itertools.product(splits, CONDITIONS, range(3)):
        path = runs / f"{kind}_{condition}_split{split}_seed{seed}.csv"
        if path.exists(): continue
        t = time.time(); ids = stratified_split(index, 20_000 + split, .8, .25)
        ids = {k: torch.tensor(v, device=device) for k, v in ids.items()}; tr = ids["train"]
        if condition == "lowshot42": tr = tr[torch.tensor(subset_rows(y[tr], 42), device=device)]
        if condition == "longtail50": tr = tr[torch.tensor(longtail_rows(y[tr], 50)[0], device=device)]
        model, clip = fit(x[tr], y[tr], configs, seed, classes); rows = []
        pv, pt = predict(model, x[ids["val"]]), predict(model, x[ids["test"]]); yv, yt = y[ids["val"]], y[ids["test"]]
        for i, cfg in enumerate(configs):
            rec = torch.stack([(pt[i][yt == k] == k).double().mean() for k in range(classes)]).cpu().numpy()
            rows.append(dict(sensor=kind, condition=condition, split=split, seed=seed, **cfg, train_images=len(tr), clip_fraction=float(clip[i]),
                             val_top1=float((pv[i] == yv).double().mean()), test_top1=float((pt[i] == yt).double().mean()), test_macro=float(rec.mean()),
                             **{f"recall_{k}": rec[k] for k in range(classes)}))
        pd.DataFrame(rows).to_csv(path, index=False); print(path.stem, f"{time.time() - t:.1f}s", flush=True)


def check(gpu):
    """Each stacked head must match the paper's own ExtendedHead trained alone."""
    device = torch.device(f"cuda:{gpu}"); torch.manual_seed(0)
    centers = torch.randn(10, 256); y = torch.arange(10).repeat(150); x = (centers[y] + 2 * torch.randn(1500, 256)).to(device); y = y.to(device)
    model, _ = fit(x, y, CONFIGS, 1, 10, epochs=4); batch = model(x)[0]; worst = count = 0
    for i, cfg in enumerate(CONFIGS):
        if cfg["family"] == "cosine_scaled" or cfg["c"] ** .5 * cfg["r"] > 4: continue  # beyond this the float32 reference is unreliable
        seed_all(1); h = ExtendedHead(256, DIM, 10, cfg["family"], cfg["c"] or .1, cfg["r"] or 1.).to(device)
        opt = torch.optim.AdamW(h.parameters(), lr=.001, weight_decay=0.); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=4); gen = torch.Generator().manual_seed(1)
        for _ in range(4):
            for b in torch.randperm(1500, generator=gen).to(device).split(BATCH):
                opt.zero_grad(); F.cross_entropy(h(x[b])[0], y[b]).backward(); opt.step()
            sch.step()
        a = h(x)[0]; err = float((a - batch[i]).abs().max() / a.abs().max()); same = float((a.argmax(1) == batch[i].argmax(1)).double().mean())
        worst = max(worst, err); assert err < 2e-2 and same > .995, (cfg, err, same)
        count += 1
    print(f"stacked training matches ExtendedHead for {count} settings; worst relative score error {worst:.1e}")


def summarize(RUNS=RUNS, RESULTS=RESULTS):
    d = pd.concat([pd.read_csv(p) for p in sorted(RUNS.glob("*.csv"))], ignore_index=True); RESULTS.mkdir(parents=True, exist_ok=True)
    key, cfg = ["sensor", "condition", "split", "family"], ["c", "r", "scale"]
    m = d.groupby(key + cfg).agg(val=("val_top1", "mean"), test_top1=("test_top1", "mean"), test_macro=("test_macro", "mean"), clip=("clip_fraction", "mean"), n=("seed", "nunique")).reset_index()
    assert (m.n == 3).all()
    best = m.sort_values("val", ascending=False, kind="stable").groupby(key).head(1).sort_values(key)
    best["dimensionless_radius_limit"] = np.sqrt(best.c) * best.r
    best.to_csv(RESULTS / "selected_by_split.csv", index=False)
    m.groupby(["sensor", "condition", "family"] + cfg)[["val", "clip"]].mean().reset_index().to_csv(RESULTS / "validation_grid.csv", index=False)
    out = []
    for (s, c), g in best.groupby(["sensor", "condition"]):
        t = g.pivot(index="split", columns="family", values="test_top1") * 100; row = dict(sensor=s, condition=c, splits=len(t))
        row.update({f: f"{t[f].mean():.2f} ± {t[f].std():.2f}" for f in ("cosine", "cosine_scaled", "flat", "hyperbolic")})
        for b in ("flat", "cosine_scaled", "cosine"):
            v = (t["hyperbolic"] - t[b]).to_numpy(); boot = [np.mean(x) for x in itertools.product(v, repeat=len(v))]
            row[f"H-{b}"] = f"{v.mean():+.2f} [{np.percentile(boot, 2.5):+.2f}, {np.percentile(boot, 97.5):+.2f}]"
        out.append(row)
    out = pd.DataFrame(out); out.to_csv(RESULTS / "summary.csv", index=False); print(out.to_string(index=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("action", choices=["check", "train", "summarize"]); a.add_argument("--sensor", choices=["ms", "sar", "nwpu"]); a.add_argument("--fair", action="store_true")
    a.add_argument("--gpu", type=int, default=3); a.add_argument("--splits", type=int, nargs="+", default=list(range(5))); a = a.parse_args()
    {"check": lambda: check(a.gpu), "train": lambda: train(a.sensor, a.gpu, a.splits, *((FAIR, FAIR_RUNS) if a.fair else ())),
     "summarize": lambda: summarize(FAIR_RUNS, FAIR_RESULTS) if a.fair else summarize()}[a.action]()
