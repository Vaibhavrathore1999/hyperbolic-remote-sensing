# Experiment status and evidence ledger

Last reviewed: 2026-09-19 (UTC).

This page answers two separate questions: what has actually run, and what may safely be claimed from it. A CSV appearing in an output directory does not by itself mean that a stage is complete; final stages also create their summary, selection, test, and protocol artifacts.

## Current execution state

| Stage | Expected work | State | Evidence |
| --- | --- | --- | --- |
| Frozen feature cache | 31,500 images × 768 features | Complete | `cache/nwpu/manifest.json` locally; extraction summary in `results/teaching/extraction.csv` |
| Quick baseline | 6 training runs | Complete and verified | `results/quick/` |
| Full baseline | 72 training runs | Complete and verified | `results/full/runs.csv`, `results/full/verification.json` |
| Equal-width control | 6 selected checkpoints evaluated | Complete and verified | `results/full/matched/` |
| Hierarchy extension | 6 existing leaf-only checkpoints rescored; 6 joint-loss runs | Complete computationally | `results/extensions/01_hierarchy/` |
| Low-shot extension | 4 shot levels × 2 geometries × 3 seeds = 24 runs | Complete computationally | `results/extensions/02_lowshot/` |
| Curvature/clipping/flat ablation | 75 hyperbolic + 15 flat-distance runs, then selected tests | Complete computationally | `results/extensions/03_ablation/` |
| Long-tail extension | 2 imbalance ratios × 3 heads × 3 seeds = 18 runs | Complete computationally | `results/extensions/04_longtail/` |
| Synthetic tree mechanism | 2 geometries × 3 seeds | Complete computationally | `results/extensions/05_synthetic/` |
| Extension figures | Low-shot, ablation, and long-tail figures | Complete | `figures/extensions/` |
| Trainable-backbone scratch study | 3 conditions × 3 heads × 3 seeds = 27 runs | Complete computationally | `results/scratch/`, `SCRATCH_EXPERIMENT_REPORT.md` |

The ablation completed all 90 intended runs without failure. Its final files are:

```text
results/extensions/03_ablation/validation_by_seed.csv
results/extensions/03_ablation/validation_summary_long.csv
results/extensions/03_ablation/selected.csv
results/extensions/03_ablation/selected_test_by_seed.csv
results/extensions/03_ablation/selected_test_summary.csv
results/extensions/03_ablation/protocol.json
```

## Established baseline result

At equal width (`d = 128`), the three-seed means are 77.02% top-1 for the cosine Euclidean head and 77.37% for the clipped hyperbolic head at `c = 0.1`. The observed difference is +0.3439 percentage points. Recall@10 increases by 0.0390 percentage points, while Hit@10 decreases by 0.0582 percentage points. Hyperbolic head training takes about 1.993 times as long per epoch in this implementation.

The defensible conclusion is narrow: changing the head gives a small, setting-dependent difference on one frozen representation, one split, and one dataset, with additional compute. It is not a general comparison of Euclidean and hyperbolic representation learning.

## Completed extension observations

These are descriptive three-seed results and should remain labeled provisional while the taxonomy mapping awaits human verification.

- Re-scoring the equal-width leaf-only models gives hierarchical F1 of 82.01% for Euclidean and 82.09% for hyperbolic. Coarse level-1 accuracy moves in the opposite direction (86.99% versus 86.82%), while parent-subtree precision@10 increases (84.46% versus 85.17%). This is mixed, not uniform evidence.
- The first joint leaf-plus-coarse loss implementation substantially lowers leaf top-1 for both heads relative to the leaf-only baseline: 62.13% for cosine and 71.92% for hyperbolic. This negative outcome is retained and requires diagnosis before the joint loss is used as a recommendation.
- In the nested low-shot study, hyperbolic minus cosine top-1 is approximately +0.12, +1.60, +4.42, and +3.69 percentage points at 4, 21, 42, and 105 images per class, respectively. The near-null four-shot result is as important as the larger mid-shot differences.
- Validation selected radius 4 for both the flat-distance and hyperbolic heads. Flat slightly exceeded hyperbolic on balanced test data (88.25% versus 88.22% top-1), so the large gain over cosine is not curvature-specific.
- Hyperbolic modestly exceeded the selected flat control under long-tailed training: +0.54 points at imbalance ratio 10 and +0.69 points at ratio 50, with the clearest improvement among scarce classes.
- In the constructed tree test, Poincaré embeddings reduced held-out stress from 0.0617 to 0.0301 and improved leaf parent precision@1 from 96.02% to 99.18%.

Source tables: `results/extensions/*/*summary.csv`. Full interpretation and claim boundaries are in `EXTENDED_EXPERIMENT_REPORT.md`.

The separate from-scratch Conv-4 study is also complete. It gives a large distance-head gain over cosine on balanced training (52.22–52.34% versus 44.80%), but cosine wins the 42-shot and 50:1 long-tail conditions. These results answer a different question from the frozen-backbone study; see `SCRATCH_EXPERIMENT_REPORT.md` and `results/scratch/`.

## Taxonomy gate

`configs/nwpu_taxonomy.json` encodes the 11-coarse/45-fine author-defined labeling in Table 1 of Li et al., *Applied Sciences*, 12(17):8705 (2022), DOI `10.3390/app12178705`.

The mapping is intentionally marked `human_verified: false`. Before any paper submission, a human author must compare all 45 mappings against Table 1 and resolve the source label `Iceberg` versus the NWPU directory name `snowberg`. Until then:

- call the results **provisional hierarchy-aware evaluation**;
- do not call the grouping the original or standard NWPU taxonomy;
- do not imply that a model discovered the hierarchy; and
- do not remove the warning from the configuration or manuscript.

## Re-running safely

```bash
# Compatible image runs are reused; inspect any retained failures
find runs/extensions -name failure.txt -print

# Regenerate PDF figures from final CSVs
python -m src.extensions figures
```

Do not edit a live result CSV. The runner rewrites it from its in-memory ledger after every completed run.

## Next actions

1. Have a human author verify the published taxonomy mapping.
2. Copy numbers into the manuscript only from `EXTENDED_EXPERIMENT_REPORT.md` and its source CSVs.
3. Consider a split-resampling study before making inferential claims.
4. Add a repository license and archival identifier before public release.
