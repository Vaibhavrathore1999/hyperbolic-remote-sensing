"""Build a detailed paper-writing report from saved artifacts; never train."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/paper_report"
INPUTS = set()


def csv(path):
    path = ROOT / path
    INPUTS.add(path)
    return pd.read_csv(path)


def js(path):
    path = ROOT / path
    INPUTS.add(path)
    return json.loads(path.read_text())


def pm(values, scale=1., digits=4):
    values = np.asarray(values, dtype=float) * scale
    return f"{values.mean():.{digits}f} ± {values.std(ddof=1):.{digits}f}"


def table(name, frame):
    frame.to_csv(OUT / f"{name}.csv", index=False)
    def cell(x):
        return str(x).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(map(cell, frame.columns)) + " |",
             "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    lines += ["| " + " | ".join(map(cell, row)) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join(lines) + f"\n\nTable data: [CSV](results/paper_report/{name}.csv)."


def group_pair(frame):
    a = frame[frame.geometry.eq("euclidean")].sort_values("seed").set_index("seed")
    b = frame[frame.geometry.eq("hyperbolic")].sort_values("seed").set_index("seed")
    assert a.index.tolist() == b.index.tolist() == [0, 1, 2]
    assert frame.evaluation_status.eq("complete").all()
    return a, b


def compare(frame, name):
    a, b = group_pair(frame)
    rows, raw = [], []
    for metric in ["top1", "recall@1", "recall@5", "recall@10", "hit@1", "hit@5", "hit@10"]:
        delta = (b[metric] - a[metric]) * 100
        rows.append({"Metric (%)": metric, "Euclidean mean ± SD": pm(a[metric],100),
                     "Hyperbolic mean ± SD": pm(b[metric],100), "Paired Δ (H−E), pp, mean ± SD": pm(delta),
                     "Direction of mean": "equal" if abs(delta.mean()) < 1e-10 else "higher" if delta.mean() > 0 else "lower"})
        raw.append(dict(metric=metric, euclidean_mean=a[metric].mean(),euclidean_std=a[metric].std(ddof=1),
                        hyperbolic_mean=b[metric].mean(),hyperbolic_std=b[metric].std(ddof=1),
                        paired_delta_pp_mean=delta.mean(),paired_delta_pp_std=delta.std(ddof=1),n=3))
    pd.DataFrame(raw).to_csv(OUT / f"{name}_numeric.csv",index=False)
    return table(name,pd.DataFrame(rows))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cfg = js("configs/experiment.json")
    manifest = js("cache/nwpu/manifest.json")
    taxonomy = js("configs/nwpu_taxonomy.json")
    verification = js("results/full/verification.json")
    index = csv("cache/nwpu/index.csv")
    runs = csv("results/full/runs.csv")
    quick_runs = csv("results/quick/runs.csv")
    sweep = csv("results/full/validation_sweep.csv")
    selected = csv("results/full/selected.csv")
    matched_selected = csv("results/full/matched/selected.csv")
    main_test = csv("results/full/test_by_seed.csv")
    matched = csv("results/full/matched/test_by_seed.csv")
    quick = csv("results/quick/test_by_seed.csv")
    epochs = csv("results/full/epochs.csv")
    hyper = csv("results/full/hyperbolicity_by_seed.csv")
    js("results/full/hyperbolicity_protocol.json")
    js("results/full/matched/protocol.json")
    assert len(runs) == 72 and runs.status.eq("complete").all()
    assert matched.dim.nunique() == 1 and int(matched.dim.iloc[0]) == 128
    assert not taxonomy["human_verified"]  # Template intentionally describes the present source gap.
    a, b = group_pair(matched)
    ai, bi = group_pair(main_test)
    context = {}
    split_rows = []
    for mode, view in [("Full",index),("Quick",index[index.quick])]:
        row = {"Protocol":mode,"Classes":view.label.nunique(),"Images":len(view)}
        for part in ["train","val","test"]:
            group = view[view.split.eq(part)]
            per_class = group.groupby("label").size()
            assert per_class.nunique() == 1
            row[f"{part} total"] = len(group)
            row[f"{part} per class"] = int(per_class.iloc[0])
        split_rows.append(row)
    context["SPLITS"] = table("splits",pd.DataFrame(split_rows))
    context["PRIMARY"] = compare(matched,"matched_metrics")
    context["INDEPENDENT"] = compare(main_test,"independent_metrics")
    context["QUICK"] = compare(quick,"quick_metrics")
    sw = []
    for row in sweep.to_dict("records"):
        sw.append({"Geometry":row["geometry"],"Dimension":int(row["dim"]),
                   "Curvature": "—" if row["geometry"] == "euclidean" else "learned (initial 1)" if row["learnable"] else f"{row['curvature']:g}",
                   "Validation top-1 (%), mean ± SD":f"{100*row['val_top1_mean']:.4f} ± {100*row['val_top1_std']:.4f}",
                   "Successful seeds":int(row["success_count"]),"Failed seeds":int(row["failure_count"])})
    context["SWEEP"] = table("validation_sweep",pd.DataFrame(sw))
    learned = []
    for dim, group in runs[runs.learnable].groupby("dim"):
        learned.append({"Dimension":int(dim),"Final c, mean ± SD":pm(group.final_curvature, digits=6),
                        "Validation top-1 (%), mean ± SD":pm(group.val_top1,100),
                        "Final training clipped (%), mean ± SD":pm(group.last_train_clip_fraction,100,6)})
    context["LEARNED"] = table("learned_curvature",pd.DataFrame(learned))
    params = pd.DataFrame([{"Dimension":d,"Fixed-c/Euclidean trainable parameters":d*(768+1+45),
                            "Learnable-c trainable parameters":d*(768+1+45)+1} for d in cfg["dimensions"]])
    context["PARAMETERS"] = table("parameter_counts",params)
    selected_rows = []
    for label, frame in [("Independent",selected),("Equal width",matched_selected)]:
        for row in frame.to_dict("records"):
            selected_rows.append({"Selection":label,"Geometry":row["geometry"],"Dimension":int(row["dim"]),
                                  "c": "—" if row["geometry"] == "euclidean" else row["curvature"],
                                  "Validation top-1 (%), mean ± SD":f"{100*row['val_top1_mean']:.4f} ± {100*row['val_top1_std']:.4f}"})
    context["SELECTION"] = table("selected_settings",pd.DataFrame(selected_rows))
    costs, cost_numeric, radial, clipping = [], [], [], []
    for label, frame, settings in [("Equal width",matched,matched_selected),("Independent",main_test,selected)]:
        for spec in settings.to_dict("records"):
            mask = (runs.geometry.eq(spec["geometry"]) & runs.dim.eq(spec["dim"]) &
                    runs.curvature.eq(spec["curvature"]) & runs.learnable.eq(spec["learnable"]))
            group = runs[mask].sort_values("seed")
            evaluation = frame[frame.geometry.eq(spec["geometry"])].sort_values("seed")
            assert len(group) == len(evaluation) == 3
            costs.append({"Comparison":label,"Geometry":spec["geometry"],"Dimension":int(spec["dim"]),
                          "Epoch s, mean ± SD":pm(group.mean_epoch_seconds),
                          "30-epoch run s, mean ± SD":pm(group.total_seconds),
                          "Retrieval s, mean ± SD":pm(evaluation.retrieval_seconds),
                          "Peak allocated MiB, mean ± SD":pm(group.peak_gpu_bytes / 2**20, digits=3)})
            cost_numeric.append(dict(comparison=label,geometry=spec["geometry"],dim=int(spec["dim"]),
                epoch_mean=group.mean_epoch_seconds.mean(),epoch_std=group.mean_epoch_seconds.std(ddof=1),
                run_mean=group.total_seconds.mean(),run_std=group.total_seconds.std(ddof=1),
                retrieval_mean=evaluation.retrieval_seconds.mean(),retrieval_std=evaluation.retrieval_seconds.std(ddof=1)))
            clipping.append({"Comparison":label,"Geometry":spec["geometry"],
                             "Final training clipped (%), mean ± SD":pm(group.last_train_clip_fraction,100,6),
                             "Test clipped (%), mean ± SD":pm(evaluation.test_clip_fraction,100,6)})
    context["COSTS"] = table("costs",pd.DataFrame(costs))
    pd.DataFrame(cost_numeric).to_csv(OUT / "costs_numeric.csv",index=False)
    context["CLIPPING"] = table("clipping",pd.DataFrame(clipping))
    for geometry, group in matched.groupby("geometry"):
        seed_stats = []
        for record in group.to_dict("records"):
            images = csv(f"results/full/matched/radii_{record['run_id']}.csv")
            prototypes = csv(f"results/full/matched/prototypes_{record['run_id']}.csv")
            seed_stats.append(dict(seed=record["seed"],image_radius=images.radius.mean(),
                                   image_coordinate_norm=images.coordinate_norm.mean(),
                                   dimensionless_radius=images.dimensionless_radius.mean(),
                                   prototype_radius=prototypes.radius.mean()))
        stats = pd.DataFrame(seed_stats)
        stats.to_csv(OUT / f"radial_{geometry}_by_seed.csv",index=False)
        radial.append({"Geometry":geometry,"Mean image geodesic/Euclidean radius ± seed SD":pm(stats.image_radius,digits=8),
                       "Mean coordinate norm ± seed SD":pm(stats.image_coordinate_norm,digits=8),
                       "Mean dimensionless ball radius ± seed SD":"N/A" if geometry == "euclidean" else pm(stats.dimensionless_radius,digits=8),
                       "Mean prototype radius ± seed SD":pm(stats.prototype_radius,digits=8)})
    context["RADIAL"] = table("radial_diagnostics",pd.DataFrame(radial))
    htable = hyper.rename(columns={"seed":"Sampling seed","mean":"Mean δ/diameter","std":"Within-sample SD","median":"Median","max":"Sampled maximum"})
    for col in htable.columns[1:]:
        htable[col] = htable[col].map(lambda x:f"{x:.8f}")
    context["HYPERBOLICITY"] = table("hyperbolicity",htable)
    context["DELTA_MEAN"] = pm(hyper["mean"],digits=8)
    context["DELTA_MAX"] = pm(hyper["max"],digits=8)
    context["DELTA_LARGEST"] = f"{hyper['max'].max():.8f}"
    unique_test = pd.concat([matched,main_test]).drop_duplicates("run_id").sort_values(["geometry","dim","seed"])
    raw_rows = []
    for row in unique_test.to_dict("records"):
        rr = {"Geometry":row["geometry"],"Dimension":int(row["dim"]),"Seed":int(row["seed"])}
        for metric in ["top1","recall@1","recall@5","recall@10","hit@1","hit@5","hit@10"]:
            rr[metric+" (%)"] = f"{100*row[metric]:.6f}"
        raw_rows.append(rr)
    context["SEEDS"] = table("test_per_seed",pd.DataFrame(raw_rows))
    # New descriptive report analyses use saved predictions only, never refit models.
    class_rows, paired_rows = [], []
    for seed in cfg["seeds"]:
        ea = csv(f"results/full/matched/predictions_{a.loc[seed,'run_id']}.csv")
        hb = csv(f"results/full/matched/predictions_{b.loc[seed,'run_id']}.csv")
        assert np.array_equal(ea.row,hb.row) and np.array_equal(ea.truth,hb.truth)
        ec, hc = ea.prediction.eq(ea.truth), hb.prediction.eq(hb.truth)
        paired_rows.append(dict(seed=seed,both_correct=int((ec & hc).sum()),euclidean_only_correct=int((ec & ~hc).sum()),
                               hyperbolic_only_correct=int((~ec & hc).sum()),both_wrong=int((~ec & ~hc).sum()),
                               net_additional_correct=int(hc.sum()-ec.sum())))
        for label in sorted(ea.truth.unique()):
            mask = ea.truth.eq(label)
            name = index.loc[index.label.eq(label),"class_name"].iloc[0]
            class_rows.append(dict(class_name=name,seed=seed,n_test=int(mask.sum()),euclidean=ec[mask].mean(),hyperbolic=hc[mask].mean(),delta_pp=100*(hc[mask].mean()-ec[mask].mean())))
    class_raw = pd.DataFrame(class_rows)
    class_raw.to_csv(OUT / "per_class_by_seed.csv",index=False)
    per_class, raw_class_summary = [], []
    for name, group in class_raw.groupby("class_name",sort=True):
        per_class.append({"Class":name,"Test images per seed":int(group.n_test.iloc[0]),
                          "Euclidean top-1 (%), mean ± SD":pm(group.euclidean,100,3),
                          "Hyperbolic top-1 (%), mean ± SD":pm(group.hyperbolic,100,3),
                          "Δ (H−E), pp, mean ± SD":pm(group.delta_pp,digits=3)})
        raw_class_summary.append(dict(class_name=name,delta_pp_mean=group.delta_pp.mean()))
    context["PER_CLASS"] = table("per_class_accuracy",pd.DataFrame(per_class))
    paired = pd.DataFrame(paired_rows)
    context["DISAGREEMENTS"] = table("paired_correctness",paired)
    context["NET_CORRECT"] = pm(paired.net_additional_correct,digits=3)
    deltas = pd.DataFrame(raw_class_summary).delta_pp_mean
    context["CLASS_COUNTS"] = f"{int((deltas>1e-10).sum())} positive, {int((deltas < -1e-10).sum())} negative, and {int((deltas.abs() <= 1e-10).sum())} tied"
    steps = []
    for row in matched_selected.to_dict("records"):
        frame = epochs[epochs.geometry.eq(row["geometry"]) & epochs.dim.eq(row["dim"]) &
                       epochs.curvature.eq(row["curvature"]) & epochs.learnable.eq(row["learnable"])]
        for epoch, group in frame[frame.epoch.isin([1,10,20,30])].groupby("epoch"):
            steps.append({"Geometry":row["geometry"],"Epoch":int(epoch),"Training CE, mean ± SD":pm(group.loss),
                          "Validation top-1 (%), mean ± SD":pm(group.val_top1,100),
                          "Training clipped (%), mean ± SD":pm(group.train_clip_fraction,100,4)})
    context["LEARNING"] = table("learning_milestones",pd.DataFrame(steps))
    ledger = []
    for row in runs.to_dict("records"):
        ledger.append({"Run ID":row["run_id"],"Validation top-1 (%)":f"{100*row['val_top1']:.4f}",
                       "Final c":"—" if row["geometry"] == "euclidean" else f"{row['final_curvature']:.6f}",
                       "Final clipped (%)":f"{100*row['last_train_clip_fraction']:.6f}",
                       "Mean epoch s":f"{row['mean_epoch_seconds']:.4f}","Run s":f"{row['total_seconds']:.3f}","Status":row["status"]})
    context["LEDGER"] = table("full_run_ledger",pd.DataFrame(ledger))
    gallery_per_class = index[index.split.eq("train")].groupby("label").size()
    assert gallery_per_class.nunique() == 1
    relevant = int(gallery_per_class.iloc[0])
    context["CEILINGS"] = table("recall_ceilings",pd.DataFrame([{"k":k,"Relevant gallery images/query":relevant,"Full Recall@k ceiling (%)":f"{100*k/relevant:.6f}","Quick Recall@k ceiling (%)":f"{100*k/60:.6f}"} for k in [1,5,10]]))
    context["E_NEIGHBORS"] = pm(a["recall@10"]*relevant,digits=4)
    context["H_NEIGHBORS"] = pm(b["recall@10"]*relevant,digits=4)
    context["E_TOP1"] = pm(a.top1,100,2)
    context["H_TOP1"] = pm(b.top1,100,2)
    context["PRIMARY_DELTA"] = f"{100*(b.top1-a.top1).mean():.4f}"
    context["INDEPENDENT_DELTA"] = f"{100*(bi.top1-ai.top1).mean():.4f}"
    context["E_RECALL10"] = pm(a["recall@10"],100,4)
    context["H_RECALL10"] = pm(b["recall@10"],100,4)
    context["E_HIT10"] = pm(a["hit@10"],100,4)
    context["H_HIT10"] = pm(b["hit@10"],100,4)
    context["HIT_DELTA"] = f"{100*(b['hit@10']-a['hit@10']).mean():.4f}"
    cn = pd.DataFrame(cost_numeric)
    ca = cn[cn.comparison.eq("Equal width")].set_index("geometry")
    context["E_EPOCH"] = f"{ca.loc['euclidean','epoch_mean']:.4f} ± {ca.loc['euclidean','epoch_std']:.4f}"
    context["H_EPOCH"] = f"{ca.loc['hyperbolic','epoch_mean']:.4f} ± {ca.loc['hyperbolic','epoch_std']:.4f}"
    context["EPOCH_RATIO"] = f"{ca.loc['hyperbolic','epoch_mean']/ca.loc['euclidean','epoch_mean']:.3f}"
    context["SEARCH_RATIO"] = f"{ca.loc['hyperbolic','retrieval_mean']/ca.loc['euclidean','retrieval_mean']:.3f}"
    context["EXTRACTION_SECONDS"] = f"{manifest['seconds']:.3f}"
    context["SWEEP_SECONDS"] = f"{runs.total_seconds.sum():.3f}"
    context["SWEEP_MINUTES"] = f"{runs.total_seconds.sum()/60:.3f}"
    context["E_GRID_SECONDS"] = f"{runs[runs.geometry.eq('euclidean')].total_seconds.sum():.3f}"
    context["H_GRID_SECONDS"] = f"{runs[runs.geometry.eq('hyperbolic')].total_seconds.sum():.3f}"
    context["QUICK_SECONDS"] = f"{quick_runs.total_seconds.sum():.3f}"
    context["INDEPENDENT_SEARCH_SECONDS"] = f"{main_test.retrieval_seconds.sum():.3f}"
    context["MATCHED_SEARCH_SECONDS"] = f"{matched.retrieval_seconds.sum():.3f}"
    context["FEATURE_MIB"] = f"{(ROOT/'cache/nwpu/features.npy').stat().st_size / 2**20:.3f}"
    context["INVENTORY_HASH"] = manifest["inventory_hash"]
    context["INDEX_HASH"] = manifest["index_hash"]
    context["TESTS"] = str(verification["unit_tests_run"])
    context["CELLS"] = str(verification["executed_notebook_code_cells"])
    template_path = ROOT / "src/paper_report_template.md"
    INPUTS.add(template_path)
    text = template_path.read_text()
    required = set(re.findall(r"\{\{([A-Z0-9_]+)\}\}",text))
    assert required <= context.keys(), required - context.keys()
    for key in required:
        text = text.replace("{{"+key+"}}",context[key])
    assert not re.search(r"\{\{[A-Z0-9_]+\}\}",text)
    (ROOT / "PAPER_CASE_STUDY_REPORT.md").write_text(text)
    INPUTS.add(Path(__file__).resolve())
    provenance = {str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(INPUTS)}
    (OUT / "source_hashes.json").write_text(json.dumps(provenance,indent=2)+"\n")
    print(f"Wrote PAPER_CASE_STUDY_REPORT.md ({len(text.split())} words), with {len(list(OUT.glob('*.csv')))} supporting CSVs.")
    print("Matched test top-1 (%):",context["E_TOP1"],"vs",context["H_TOP1"])
    print("Per-class mean differences:",context["CLASS_COUNTS"])


if __name__ == "__main__":
    main()
