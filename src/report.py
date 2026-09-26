"""Build CSV tables, default-color matplotlib PDFs, and evidence-based prose."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import ROOT, read_json


def summarize(frame, group_columns, metrics):
    rows = []
    for key, group in frame.groupby(group_columns, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            rows.append(dict(zip(group_columns,key), metric=metric,n=len(values),
                             mean=values.mean(),std=values.std(ddof=1)))
    return pd.DataFrame(rows)


def build_report(mode):
    results, figures = ROOT / "results" / mode, ROOT / "figures" / mode
    figures.mkdir(parents=True,exist_ok=True)
    runs = pd.read_csv(results / "runs.csv")
    test = pd.read_csv(results / "test_by_seed.csv")
    success = test[test.evaluation_status == "complete"]
    metadata = {"geometry","dim","curvature","learnable","seed","run_id","evaluation_status","error","prototype_radius_depth_status"}
    metrics = [c for c in success.columns if c not in metadata and pd.api.types.is_numeric_dtype(success[c])]
    summary = summarize(success,["geometry"],metrics)
    summary.to_csv(results / "test_summary.csv",index=False)
    timing = summarize(runs[runs.status == "complete"],["geometry","dim","curvature","learnable"],
                       ["mean_epoch_seconds","total_seconds","peak_gpu_bytes","last_train_clip_fraction"])
    timing.to_csv(results / "cost_summary.csv",index=False)
    epoch_frames = []
    for row in runs.to_dict("records"):
        path = ROOT / "runs" / mode / row["run_id"] / "epochs.csv"
        if path.exists():
            frame = pd.read_csv(path)
            for key in ["run_id","geometry","dim","curvature","learnable","seed"]:
                frame[key] = row[key]
            epoch_frames.append(frame)
    epochs = pd.concat(epoch_frames,ignore_index=True)
    epochs.to_csv(results / "epochs.csv",index=False)
    selected = pd.read_csv(results / "selected.csv")
    keys = ["geometry","dim","curvature","learnable"]
    selected_epochs = epochs.merge(selected[keys],on=keys)
    curve = selected_epochs.groupby(["geometry","epoch"]).agg(
        val_mean=("val_top1","mean"),val_std=("val_top1","std"),
        clip_mean=("train_clip_fraction","mean"),clip_std=("train_clip_fraction","std"),
        epoch_seconds_mean=("seconds","mean"),epoch_seconds_std=("seconds","std")).reset_index()
    curve.to_csv(results / "learning_curve_summary.csv",index=False)
    fig,axes = plt.subplots(1,3,figsize=(12,3.5))
    for geometry,group in curve.groupby("geometry"):
        for ax,mean,std in zip(axes,["val_mean","clip_mean","epoch_seconds_mean"],["val_std","clip_std","epoch_seconds_std"]):
            ax.errorbar(group.epoch,group[mean],yerr=group[std],label=geometry,capsize=2)
    for ax,label in zip(axes,["Validation top-1","Training clipped fraction","Seconds per training epoch"]):
        ax.set(xlabel="Epoch",ylabel=label)
        ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "learning_and_cost.pdf")
    plt.close(fig)
    plotted = ["top1","recall@10","hit@10"]
    if "hierarchical_f1" in metrics:
        plotted += ["hierarchical_f1","tree_distance@10","parent_precision@10"]
    fig,axes = plt.subplots(1,len(plotted),figsize=(4*len(plotted),3.6),squeeze=False)
    for ax,metric in zip(axes[0],plotted):
        table = summary[summary.metric == metric]
        labels = [f"{g}\nd={int(selected.loc[selected.geometry == g, 'dim'].iloc[0])}" for g in table.geometry]
        ax.bar(labels,table["mean"],yerr=table["std"],capsize=4)
        ax.set(ylabel=metric,title="Mean ± sample SD across seeds")
    fig.tight_layout()
    fig.savefig(figures / "test_metrics.pdf")
    plt.close(fig)
    sweep = pd.read_csv(results / "validation_sweep.csv")
    fig,ax = plt.subplots(figsize=(7,4))
    for (geometry,c,learned),group in sweep.groupby(["geometry","curvature","learnable"]):
        label = geometry if geometry == "euclidean" else ("hyperbolic learned c" if learned else f"hyperbolic c={c:g}")
        ax.errorbar(group.dim,group.val_top1_mean,yerr=group.val_top1_std,marker="o",capsize=3,label=label)
    ax.set(xlabel="Projection dimension",ylabel="Validation top-1",xticks=sorted(sweep.dim.unique()))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "validation_sweep.pdf")
    plt.close(fig)
    radial_frames = []
    for row in success.to_dict("records"):
        frame = pd.read_csv(results / f"radii_{row['run_id']}.csv")
        frame["geometry"],frame["seed"] = row["geometry"],row["seed"]
        radial_frames.append(frame)
    if radial_frames:
        radial = pd.concat(radial_frames,ignore_index=True)
        # Seed-wise distributions retain the run as the unit of replication.
        radial.groupby(["geometry","seed","class_name"]).radius.agg(["mean","std","median"]).to_csv(results / "fine_radius_by_seed.csv")
        fig,axes = plt.subplots(1,2,figsize=(10,3.8))
        radius_bins = np.linspace(0, max(1., float(radial.radius.max())) * 1.05, 41)
        for geometry,group in radial.groupby("geometry"):
            axes[0].hist(group.radius,bins=radius_bins,histtype="step",density=True,label=geometry)
            if geometry == "hyperbolic":
                axes[1].hist(group.dimensionless_radius,bins=np.linspace(0,1,41),histtype="step",density=True,label=geometry)
        axes[0].set(xlabel="Distance from origin (geometry-specific units)",ylabel="Density")
        axes[1].set(xlabel="Dimensionless ball radius √c ||x||",ylabel="Density",xlim=(0,1))
        for ax in axes:
            ax.legend()
        fig.tight_layout()
        fig.savefig(figures / "radial_distributions.pdf")
        plt.close(fig)
        fine = radial.groupby(["geometry","seed","class_name"]).radius.mean().reset_index()
        fine_summary = fine.groupby(["geometry","class_name"]).radius.agg(["mean","std"]).reset_index()
        fine_summary.to_csv(results / "fine_radius_summary.csv",index=False)
        fig,ax = plt.subplots(figsize=(9,11))
        names = sorted(radial.class_name.unique())
        for geometry,group in fine_summary.groupby("geometry"):
            group = group.set_index("class_name").reindex(names)
            ax.errorbar(group["mean"],np.arange(len(names)),xerr=group["std"],fmt="o",markersize=3,label=geometry)
        ax.set(yticks=np.arange(len(names)),yticklabels=names,xlabel="Mean radius ± SD across seeds")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures / "fine_class_radii.pdf")
        plt.close(fig)
        if "coarse_class" in radial:
            coarse = radial.groupby(["geometry","seed","coarse_class"]).radius.mean().reset_index()
            coarse.to_csv(results / "coarse_radius_by_seed.csv",index=False)
            coarse_summary = coarse.groupby(["geometry","coarse_class"]).radius.agg(["mean","std"]).reset_index()
            coarse_summary.to_csv(results / "coarse_radius_summary.csv",index=False)
            fig,ax = plt.subplots(figsize=(9,5))
            for geometry,group in coarse_summary.groupby("geometry"):
                ax.errorbar(group.coarse_class,group["mean"],yerr=group["std"],fmt="o",label=geometry)
            ax.set(ylabel="Mean image radius grouped by coarse label")
            ax.tick_params(axis="x",rotation=35)
            ax.legend()
            fig.tight_layout()
            fig.savefig(figures / "coarse_class_radii.pdf")
            plt.close(fig)
    quad_path = results / "quadruples.csv"
    if quad_path.exists():
        quadruples = pd.read_csv(quad_path)
        fig,ax = plt.subplots(figsize=(6,4))
        for seed,group in quadruples.groupby("seed"):
            ax.hist(group.normalized_delta,bins=50,histtype="step",density=True,label=f"seed {seed}")
        ax.set(xlabel="Sampled δ / quadruple diameter",ylabel="Density")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures / "sampled_hyperbolicity.pdf")
        plt.close(fig)
    lines = [f"# Computed conclusions ({mode})", "",
             "These are descriptive comparisons on one fixed split. Three optimization seeds do not establish statistical significance or robustness to a new dataset.", ""]
    if selected.dim.nunique() > 1:
        widths = ", ".join(f"{r.geometry}: {int(r.dim)}" for r in selected.itertuples())
        lines += [f"The independently validation-selected heads have different widths ({widths}). Their comparison is not an equal-width geometry control; use the additional matched-width table for that question.", ""]
    for metric in plotted:
        table = summary[summary.metric == metric].set_index("geometry")
        if {"euclidean","hyperbolic"}.issubset(table.index) and (table.n == 3).all():
            a,b = table.loc["euclidean"],table.loc["hyperbolic"]
            equal = np.isclose(a["mean"], b["mean"], rtol=0, atol=1e-12)
            direction = "equal" if equal else "higher" if b["mean"] > a["mean"] else "lower"
            better = not equal and ((b["mean"] < a["mean"]) if "tree_distance" in metric else (b["mean"] > a["mean"]))
            lines.append(f"- {metric}: Euclidean {a['mean']:.6f} ± {a['std']:.6f}; hyperbolic {b['mean']:.6f} ± {b['std']:.6f}. Hyperbolic is {direction}" + (" (favorable)." if better else " (no improvement)."))
    complete = runs[runs.status == "complete"]
    lines += ["",f"Training failures: {int((runs.status != 'complete').sum())}/{len(runs)}. Test evaluation failures: {int((test.evaluation_status != 'complete').sum())}/{len(test)}."]
    selected_cost = complete.merge(selected[keys],on=keys)
    for geometry,group in selected_cost.groupby("geometry"):
        lines.append(f"Selected {geometry}: training epoch {group.mean_epoch_seconds.mean():.4f} ± {group.mean_epoch_seconds.std(ddof=1):.4f} s across {len(group)} seeds.")
        if geometry == "hyperbolic":
            clipped = group.last_train_clip_fraction
            lines.append(f"Selected hyperbolic final-epoch training fraction clipped: {clipped.mean():.6f} ± {clipped.std(ddof=1):.6f}.")
            if clipped.mean() > .99:
                lines.append("Nearly all training features hit the clipping threshold. Image radii are strongly constrained; this is not evidence that learned radius encodes taxonomy depth.")
    lines.append(f"Total recorded head-training/validation run time across the grid: {complete.total_seconds.sum():.1f} s. Retrieval scoring time across selected successful runs: {success.retrieval_seconds.sum():.1f} s. These exclude setup, reporting, and feature extraction.")
    matched_path = results / "matched/test_summary.csv"
    if matched_path.exists():
        matched = pd.read_csv(matched_path)
        matched_protocol = read_json(results / "matched/protocol.json")
        lines += ["", f"Equal-width control (dimension {matched_protocol['width']}, fixed using Euclidean validation before curvature selection):"]
        for metric in plotted:
            table = matched[matched.metric == metric].set_index("geometry")
            if {"euclidean","hyperbolic"}.issubset(table.index) and (table.n == 3).all():
                a,b = table.loc["euclidean"],table.loc["hyperbolic"]
                equal = np.isclose(a["mean"],b["mean"],rtol=0,atol=1e-12)
                direction = "equal" if equal else "higher" if b["mean"] > a["mean"] else "lower"
                better = not equal and ((b["mean"] < a["mean"]) if "tree_distance" in metric else (b["mean"] > a["mean"]))
                lines.append(f"- Matched {metric}: Euclidean {a['mean']:.6f} ± {a['std']:.6f}; hyperbolic {b['mean']:.6f} ± {b['std']:.6f}. Hyperbolic is {direction}" + (" (favorable)." if better else " (no improvement)."))
        matched_cost = pd.read_csv(results / "matched/cost_summary.csv")
        for row in matched_cost[matched_cost.metric == "mean_epoch_seconds"].to_dict("records"):
            lines.append(f"Matched {row['geometry']} epoch time: {row['mean']:.4f} ± {row['std']:.4f} s across {int(row['n'])} seeds.")
        fig,axes = plt.subplots(1,len(plotted),figsize=(4*len(plotted),3.6),squeeze=False)
        for ax,metric in zip(axes[0],plotted):
            table = matched[matched.metric == metric]
            ax.bar(table.geometry,table["mean"],yerr=table["std"],capsize=4)
            ax.set(ylabel=metric,title=f"Equal width {matched_protocol['width']}; mean ± SD")
        fig.tight_layout()
        fig.savefig(figures / "matched_width_test_metrics.pdf")
        plt.close(fig)
    protocol = read_json(results / "protocol.json")
    if not protocol["hierarchy_available"]:
        lines += ["", "Hierarchical precision/recall/F1, per-level accuracy, tree distance, parent-subtree retrieval precision, and coarse-class radial plots are unavailable: no verified taxonomy source was supplied."]
    lines += ["", "Prototype radius–depth correlation is not a meaningful test when all prototypes are leaves at the same taxonomy depth. It is unavailable here; internal-node prototypes were not trained.",
              "", "The paper sections were not present in this workspace. The notebook follows the supplied decision-procedure description; section-by-section alignment remains pending."]
    (results / "conclusions.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=["quick","full"],default="quick")
    args = parser.parse_args()
    build_report(args.mode)


if __name__ == "__main__":
    main()
