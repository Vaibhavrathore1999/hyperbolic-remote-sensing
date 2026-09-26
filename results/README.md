# Reading the results

`full/` contains the frozen-feature baseline and equal-width comparison used by
the case study. The public reviewer package intentionally omits the earlier
quick teaching/smoke artifacts; they are not independent data and are not used
for any reported manuscript number.

- `validation_sweep.csv`: configuration means and sample standard deviations across three seeds, including success/failure counts.
- `selected.csv`: the configuration selected for each geometry using validation only.
- `test_by_seed.csv` and `test_summary.csv`: raw selected-run metrics and their seed aggregates. `n` reports how many finite values contribute. Undefined diagnostics have `n=0`, not a fabricated zero statistic.
- `runs.csv`, `epochs.csv`, and `cost_summary.csv`: status, final clipping/curvature, and measured cost. Per-epoch timing excludes validation; total run time includes it.
- `predictions_*.csv`, `neighbors_*.csv`, `radii_*.csv`, `prototypes_*.csv`: auditable per-example or per-class outputs. Image IDs refer to `cache/nwpu/index.csv`; no images are copied here.
- `quadruples.csv`, `hyperbolicity_by_seed.csv`, `hyperbolicity_summary.csv`, and `hyperbolicity_protocol.json`: sampled training-image IDs, raw four-point values, seed summaries, and exact sampling/normalization rules.
- `protocol.json`: configuration and cache provenance used for evaluation.
- `conclusions.md`: prose generated from computed tables, including failures and limitations.
- `verification.json` and `verification_tests.txt`: reproducibility checks actually executed against saved artifacts.

`full/matched/` is the additional equal-width control: width is fixed by Euclidean validation, and curvature is selected using hyperbolic validation at that same width. It contains its own selected configuration, predictions, neighbors, seed metrics, summary, and cost table. The main `full/` comparison selects each geometry independently and can have different widths; it must not be described as an equal-width control.

## Preregistered extensions

`extensions/01_hierarchy/` contains provisional hierarchy-aware re-evaluation and joint-training outputs. `extensions/02_lowshot/` contains the nested low-shot study. `extensions/03_ablation/` contains the complete 90-run curvature/clipping/flat-distance validation grid plus validation-selected test results. `extensions/04_longtail/` contains the two completed imbalance protocols, including per-class results. `extensions/05_synthetic/` contains the controlled tree-mechanism study; its `by_seed_internal_node_precheck.csv` is a retained audit artifact from a corrected diagnostic and must not be reported as a final result.

`extensions/verification.json` records artifact hashes, expected run counts,
selected settings, failure counts, and figure checks. The paper-facing
interpretation and expected values are consolidated in the main
[README](../README.md); the frozen-feature preregistration is retained in
[EXTENDED_EXPERIMENT_PLAN.md](../EXTENDED_EXPERIMENT_PLAN.md).

The extension taxonomy is the published author-defined labeling from Li et al.
(2022), Table 1. It is not an original or universally standard NWPU taxonomy.
The mapping remains `human_verified: false`, so hierarchy-aware outputs must be
labeled provisional until a human checks every source entry. Completion and
claim boundaries are recorded in the main [README](../README.md), the protocol
JSON files, and the verification JSON files.

Full training used one NVIDIA L40S. Timing includes warm-up and shared-host
overhead and is not a dedicated-hardware benchmark. The pairwise metric
implementation is tested against Geoopt for both values and gradients.
