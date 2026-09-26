# Reading the results

`quick/` and `full/` are distinct protocols, not independent datasets or a controlled data-size ablation. They share the feature cache and overlap in test images. Full runs use more training images, more epochs, and validation selection from a larger configuration grid.

- `validation_sweep.csv`: configuration means and sample standard deviations across three seeds, including success/failure counts.
- `selected.csv`: the configuration selected for each geometry using validation only.
- `test_by_seed.csv` and `test_summary.csv`: raw selected-run metrics and their seed aggregates. `n` reports how many finite values contribute. Undefined diagnostics have `n=0`, not a fabricated zero statistic.
- `runs.csv`, `epochs.csv`, and `cost_summary.csv`: status, final clipping/curvature, and measured cost. Per-epoch timing excludes validation; total run time includes it.
- `predictions_*.csv`, `neighbors_*.csv`, `radii_*.csv`, `prototypes_*.csv`: auditable per-example or per-class outputs. Image IDs refer to `cache/nwpu/index.csv`; no images are copied here.
- `quadruples.csv`, `hyperbolicity_by_seed.csv`, `hyperbolicity_summary.csv`, and `hyperbolicity_protocol.json`: sampled training-image IDs, raw four-point values, seed summaries, and exact sampling/normalization rules.
- `protocol.json`: configuration and cache provenance used for evaluation.
- `conclusions.md`: prose generated from computed tables, including failures and limitations.
- `verification.json` and `verification_tests.txt`: reproducibility checks actually executed against saved artifacts.

`teaching/` contains the notebook's analytic examples and explicitly labeled synthetic demonstrations. Those are not dataset experiments.

`full/matched/` is the additional equal-width control: width is fixed by Euclidean validation, and curvature is selected using hyperbolic validation at that same width. It contains its own selected configuration, predictions, neighbors, seed metrics, summary, and cost table. The main `full/` comparison selects each geometry independently and can have different widths; it must not be described as an equal-width control.

## Preregistered extensions

`extensions/01_hierarchy/` contains provisional hierarchy-aware re-evaluation and joint-training outputs. `extensions/02_lowshot/` contains the nested low-shot study. `extensions/03_ablation/` contains the complete 90-run curvature/clipping/flat-distance validation grid plus validation-selected test results. `extensions/04_longtail/` contains the two completed imbalance protocols, including per-class results. `extensions/05_synthetic/` contains the controlled tree-mechanism study; its `by_seed_internal_node_precheck.csv` is a retained audit artifact from a corrected diagnostic and must not be reported as a final result.

`extensions/verification.json` records artifact hashes, expected run counts, selected settings, failure counts, and figure checks. The paper-facing interpretation is in [the extended experiment report](../EXTENDED_EXPERIMENT_REPORT.md).

The extension taxonomy is the published author-defined labeling from Li et al. (2022), Table 1. It is not an original or universally standard NWPU taxonomy. The mapping remains `human_verified: false`, so hierarchy-aware outputs must be labeled provisional until a human checks every source entry. See [the experiment ledger](../docs/EXPERIMENT_STATUS.md) for stage completion, dependencies, and defensible claim language.

The initial quick smoke run used geoopt's broadcast distance directly. Its artifacts were retained under the Git-ignored `runs/quick_initial_geoopt/` directory. The public quick/full results use the final equivalent pairwise metric implementation, tested against geoopt for values and gradients. Quick reruns reproduced the initial classification and retrieval metrics. Full training used GPU 0; the final quick run used a separate L40S (GPU 2) during part of that sweep. Timing includes warm-up and shared-host overhead and is not a dedicated-hardware benchmark.
