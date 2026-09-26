# Hyperbolic Heads for Remote-Sensing Images

[![Tutorial notebook](https://img.shields.io/badge/start-tutorial_notebook-2563eb)](notebooks/01_frozen_features_curved_heads.ipynb)
[![Tests](https://img.shields.io/badge/tests-14_passed-16a34a)](tests/test_core.py)
[![Artifacts](https://img.shields.io/badge/results-auditable-0f766e)](results/README.md)
[![Paper status](https://img.shields.io/badge/IEEE_GRSM-white_paper_in_preparation-f59e0b)](paper/GRSM_WHITE_PAPER.md)

A teaching-first, reproducible comparison of Euclidean and hyperbolic prototype heads on frozen remote-sensing image features. The repository is being prepared as the companion artifact for an IEEE *Geoscience and Remote Sensing Magazine* (GRSM) tutorial. It is not an accepted or published IEEE article.

The tutorial asks a practical question: **when a pretrained vision backbone is frozen, what changes when only the small classification and retrieval head uses curved geometry?** The answer is deliberately qualified. Under the main equal-width protocol, the hyperbolic head gives a small classification gain and mixed retrieval changes at roughly twice the head-training time. Some hyperbolic settings perform much worse, and the quick protocol reverses the classification result.

## Start here

Choose the path that matches what you need:

| Goal | Start with |
| --- | --- |
| Learn the geometry and run worked examples | [Executed tutorial notebook](notebooks/01_frozen_features_curved_heads.ipynb) |
| See when curvature helps and when it does not | [Executed extension notebook](notebooks/02_when_hyperbolic_helps.ipynb) |
| Compare trainable Euclidean and hyperbolic heads from scratch | [Executed scratch notebook](notebooks/03_trainable_backbone_scratch.ipynb) |
| Reproduce the baseline experiment | [Reproduction commands](#reproduce-the-baseline) |
| Understand what has and has not finished | [Experiment status](docs/EXPERIMENT_STATUS.md) |
| Audit metrics and saved artifacts | [Results guide](results/README.md) |
| Read the detailed baseline evidence | [Case-study report](PAPER_CASE_STUDY_REPORT.md) |
| See the preregistered follow-up design | [Extension plan](EXTENDED_EXPERIMENT_PLAN.md) |
| Read all follow-up results and claim boundaries | [Extended experiment report](EXTENDED_EXPERIMENT_REPORT.md) |
| Help prepare the GRSM submission | [White-paper draft](paper/GRSM_WHITE_PAPER.md) and [article outline](paper/TUTORIAL_PAPER_OUTLINE.md) |

## What you will learn

After working through the notebook and repository, a reader should be able to:

1. distinguish a Poincaré-ball representation from an ordinary normalized Euclidean embedding;
2. implement tangent clipping, the origin exponential map, and Poincaré distance safely;
3. design a controlled head-only comparison with one shared frozen feature cache;
4. separate validation selection from test evaluation and interpret multiple-seed summaries correctly;
5. distinguish classification, exact-class retrieval, and hierarchy-aware evaluation;
6. diagnose clipping saturation, curvature sensitivity, score-scale confounding, and computational cost; and
7. decide when a hyperbolic head is worth testing—and when the evidence does not justify it.

## The experiment in one picture

```text
remote-sensing image
        |
        v
frozen ImageNet ViT-B/16  ---- extracted once ---->  768-D cached feature
                                                        |
                         +------------------------------+----------------------------+
                         |                                                           |
                         v                                                           v
             affine projection                                            affine projection
             + L2 normalization                                           + tangent clipping
                         |                                                 + Poincaré exp-map
                         v                                                           v
             cosine class prototypes                                  hyperbolic class prototypes
                         |                                                           |
                         +---------------- classification / retrieval ---------------+
```

The backbone, split, optimizer family, epoch budget, and cross-entropy objective are shared. The head intervention changes normalization/clipping, point mapping, similarity, and effective score scale together. It therefore tests a practical geometry-related bundle, not curvature in isolation.

## Evidence snapshot

The baseline uses all 31,500 NWPU-RESISC45 images, one fixed 60/20/20 per-class split, and three optimization seeds. In the primary equal-width comparison at dimension 128:

| Metric | Euclidean | Hyperbolic, c = 0.1 | Mean difference |
| --- | ---: | ---: | ---: |
| Test top-1 | 77.02 ± 0.09% | 77.37 ± 0.12% | +0.3439 pp |
| Recall@10 | 1.7326 ± 0.0004% | 1.7717 ± 0.0022% | +0.0390 pp |
| Hit@10 | 94.2169 ± 0.0399% | 94.1587 ± 0.0794% | −0.0582 pp |
| Training time/epoch | 0.3166 ± 0.0118 s | 0.6310 ± 0.0087 s | 1.993× |

Values are means ± sample standard deviations over seeds 0, 1, and 2 on one split. They are not confidence intervals or evidence of statistical significance. Recall@10 is the fraction of all same-class gallery images retrieved; Hit@10 is the fraction of queries retrieving at least one same-class image.

All five preregistered follow-up stages are complete. The flat-distance control matches or slightly exceeds hyperbolic on balanced full-data classification, while hyperbolic retains a small advantage under long-tailed training and clearly fits a controlled tree metric better. Read the [extended experiment report](EXTENDED_EXPERIMENT_REPORT.md) before making a geometry-specific claim. The taxonomy is a published author-defined grouping from Li et al. (2022), not an original or universally accepted NWPU hierarchy, and remains provisional until a human checks every Table 1 entry, including the documented `Iceberg`/`snowberg` normalization.

The separate [from-scratch report](SCRATCH_EXPERIMENT_REPORT.md) shows that end-to-end training changes this conclusion: distance heads beat cosine on balanced data, but cosine wins the 42-shot and 50:1 long-tail scratch conditions.

## Setup

The recorded environment used Python 3.10.20 and an NVIDIA L40S. Create an isolated environment from the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` pins direct dependencies. `requirements-lock.txt` records the full tested Linux environment; PyTorch/CUDA wheels may need to be adapted to another platform.

Obtain NWPU-RESISC45 separately and respect its distribution terms. Raw images, cached features, and checkpoints are not distributed in this repository. The default local path is recorded in `configs/experiment.json`; override it during extraction:

```bash
python -m src.features --root /path/to/NWPU-RESISC45 --batch-size 128 --workers 4
```

## Reproduce the baseline

Run the inexpensive checks first:

```bash
python -m unittest discover -s tests -v
```

Then reproduce either the quick teaching protocol or the complete baseline:

```bash
# Six runs: two geometries × three seeds
python -m src.experiment --mode quick
python -m src.diagnostics --mode quick
python -m src.report --mode quick

# 72-run validation grid, selected-model evaluation, and equal-width control
python -m src.experiment --mode full
python -m src.matched --mode full
python -m src.diagnostics --mode full
python -m src.report --mode full

# Regenerate the notebook and verify saved artifacts
python -m src.notebook --execute
python -m src.verify --mode full
python -m src.paper_report
```

The notebook reads saved results; it never launches a sweep or extracts features. Its editable cell sources are in `src/notebook.py`.

## Run the preregistered extensions

Read [the extension plan](EXTENDED_EXPERIMENT_PLAN.md) before running these commands. Stages are resumable and keep failures; compatible completed runs are reused rather than overwritten.

```bash
python -m src.extensions hierarchy
python -m src.extensions lowshot
python -m src.extensions ablation
python -m src.extensions longtail   # depends on ablation selection
python -m src.extensions synthetic
python -m src.extensions figures   # requires low-shot, ablation, and long-tail summaries
python -m src.extension_notebook    # rebuild and execute the results-only companion notebook
python -m src.verify_extensions

# Train the compact encoder from random initialization
python -m src.scratch balanced --phase all
python -m src.scratch lowshot42 --phase all
python -m src.scratch longtail50 --phase all
python -m src.scratch figures
python -m src.scratch_notebook
python -m src.verify_scratch
```

Do not run `longtail` before `ablation` has produced `results/extensions/03_ablation/selected.csv`. See [the experiment ledger](docs/EXPERIMENT_STATUS.md) before treating an extension table as final.

## Reproducibility rules

- Data are split once with seed 2026; optimization seeds do not resample the dataset.
- Hyperparameters are selected by mean final-epoch validation top-1, never by test performance.
- Negative, null, divergent, and mixed outcomes are retained.
- Mean and sample standard deviation are reported across three optimization seeds; no significance claim is made from three seeds.
- The cosine head is a practical baseline, not the exact `c → 0` limit of the clipped distance head.
- Source images remain external and read-only. Git tracks code, compact results, figures, and provenance—not raw data, caches, or checkpoints.
- A changed configuration or implementation fingerprint refuses incompatible artifact reuse.

## Repository map

| Path | Purpose |
| --- | --- |
| `notebooks/` | Executed, teaching-first walkthrough |
| `src/` | Feature extraction, geometry, experiments, diagnostics, and report builders |
| `tests/` | Hand-checkable unit tests for geometry, taxonomy metrics, splits, retrieval, and selection |
| `configs/` | Experiment defaults and the provisional published taxonomy mapping |
| `results/full/` | Complete baseline sweep and independently selected evaluation |
| `results/full/matched/` | Primary equal-width comparison |
| `results/extensions/` | Preregistered hierarchy, low-shot, ablation, long-tail, and synthetic stages |
| `results/scratch/` | End-to-end Conv-4 training from random initialization |
| `figures/` | Publication-quality PDF plots generated from saved tables |
| `docs/` | Experiment ledger and project documentation |
| `paper/` | GRSM white-paper draft and tutorial-article outline |

## Publication and citation status

The current GRSM plan is tutorial-first: explain the design choices, controls, diagnostics, and failure modes, then use NWPU-RESISC45 as a worked example. The repository does **not** claim a new hyperbolic method, state-of-the-art performance, general superiority, or recovery of a natural NWPU hierarchy.

A citation record will be added after the author list, repository release, and archival identifier are finalized. A repository license also still needs an explicit author decision; until one is added, the absence of a license should not be interpreted as permission to redistribute the code or artifacts.

Contributions should follow [CONTRIBUTING.md](CONTRIBUTING.md), especially the rules for experiment provenance, generated files, and commit messages.
