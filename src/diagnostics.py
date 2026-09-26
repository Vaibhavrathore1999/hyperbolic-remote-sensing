"""Sampled four-point diagnostic on training features only."""
import argparse
import numpy as np
import pandas as pd

from .common import ROOT, config, write_json
from .features import load_cache


def sampled_delta(x, count, seed):
    x = np.asarray(x, dtype=np.float64)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    rng = np.random.default_rng(seed)
    quadruples = np.stack([rng.choice(len(x), 4, replace=False) for _ in range(count)])
    a, b, c, d = (x[quadruples[:,i]] for i in range(4))
    distances = np.stack([np.linalg.norm(u-v, axis=1) for u,v in [(a,b),(a,c),(a,d),(b,c),(b,d),(c,d)]],1)
    sums = np.sort(np.stack([distances[:,0]+distances[:,5], distances[:,1]+distances[:,4], distances[:,2]+distances[:,3]],1),axis=1)
    delta = (sums[:,2]-sums[:,1])/2
    diameter = distances.max(1)
    return pd.DataFrame(dict(seed=seed, sample=np.arange(count),
                             a=quadruples[:,0], b=quadruples[:,1], c=quadruples[:,2], d=quadruples[:,3],
                             delta=delta, diameter=diameter,
                             normalized_delta=np.divide(delta, diameter, out=np.zeros_like(delta), where=diameter>0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["quick","full"], default="full")
    args = parser.parse_args()
    x, index, meta = load_cache()
    mask = index.split.eq("train")
    if args.mode == "quick":
        mask &= index.quick
    ids = index.loc[mask, "row"].to_numpy()
    cfg = config()
    frames = []
    for seed in cfg["seeds"]:
        frame = sampled_delta(x[ids], cfg["quadruples"], seed)
        for col in "abcd":
            frame[col] = ids[frame[col].to_numpy()]
        frames.append(frame)
    out = ROOT / "results" / args.mode
    out.mkdir(parents=True, exist_ok=True)
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(out / "quadruples.csv", index=False)
    summary = data.groupby("seed").normalized_delta.agg(["mean","std","median","max"])
    summary.to_csv(out / "hyperbolicity_by_seed.csv")
    summary.agg(["mean","std"]).to_csv(out / "hyperbolicity_summary.csv")
    write_json(out / "hyperbolicity_protocol.json", dict(metric="Euclidean on L2-normalized frozen features", split="train", mode=args.mode,
        count_per_seed=cfg["quadruples"], seeds=cfg["seeds"], within_quadruple="uniform without replacement",
        between_quadruples="independent; repeats allowed", normalization="quadruple diameter; zero diameter maps to zero",
        delta="(largest four-point sum - second largest)/2", limitation="Sampled maximum is not global delta or proof of tree structure",
        cache_index_hash=meta["index_hash"]))


if __name__ == "__main__":
    main()
