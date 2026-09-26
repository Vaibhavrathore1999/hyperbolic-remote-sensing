# Computed conclusions (full)

These are descriptive comparisons on one fixed split. Three optimization seeds do not establish statistical significance or robustness to a new dataset.

The independently validation-selected heads have different widths (euclidean: 128, hyperbolic: 64). Their comparison is not an equal-width geometry control; use the additional matched-width table for that question.

- top1: Euclidean 0.770212 ± 0.000874; hyperbolic 0.774444 ± 0.001531. Hyperbolic is higher (favorable).
- recall@10: Euclidean 0.017326 ± 0.000004; hyperbolic 0.017759 ± 0.000035. Hyperbolic is higher (favorable).
- hit@10: Euclidean 0.942169 ± 0.000399; hyperbolic 0.944392 ± 0.000642. Hyperbolic is higher (favorable).

Training failures: 0/72. Test evaluation failures: 0/6.
Selected euclidean: training epoch 0.3166 ± 0.0118 s across 3 seeds.
Selected hyperbolic: training epoch 0.6210 ± 0.0210 s across 3 seeds.
Selected hyperbolic final-epoch training fraction clipped: 1.000000 ± 0.000000.
Nearly all training features hit the clipping threshold. Image radii are strongly constrained; this is not evidence that learned radius encodes taxonomy depth.
Total recorded head-training/validation run time across the grid: 1418.4 s. Retrieval scoring time across selected successful runs: 4.6 s. These exclude setup, reporting, and feature extraction.

Equal-width control (dimension 128, fixed using Euclidean validation before curvature selection):
- Matched top1: Euclidean 0.770212 ± 0.000874; hyperbolic 0.773651 ± 0.001240. Hyperbolic is higher (favorable).
- Matched recall@10: Euclidean 0.017326 ± 0.000004; hyperbolic 0.017717 ± 0.000022. Hyperbolic is higher (favorable).
- Matched hit@10: Euclidean 0.942169 ± 0.000399; hyperbolic 0.941587 ± 0.000794. Hyperbolic is lower (no improvement).
Matched euclidean epoch time: 0.3166 ± 0.0118 s across 3 seeds.
Matched hyperbolic epoch time: 0.6310 ± 0.0087 s across 3 seeds.

Hierarchical precision/recall/F1, per-level accuracy, tree distance, parent-subtree retrieval precision, and coarse-class radial plots are unavailable: no verified taxonomy source was supplied.

Prototype radius–depth correlation is not a meaningful test when all prototypes are leaves at the same taxonomy depth. It is unavailable here; internal-node prototypes were not trained.

The paper sections were not present in this workspace. The notebook follows the supplied decision-procedure description; section-by-section alignment remains pending.
