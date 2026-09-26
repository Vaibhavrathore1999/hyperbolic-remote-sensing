# Computed conclusions (quick)

These are descriptive comparisons on one fixed split. Three optimization seeds do not establish statistical significance or robustness to a new dataset.

- top1: Euclidean 0.628148 ± 0.014459; hyperbolic 0.619259 ± 0.005481. Hyperbolic is lower (no improvement).
- recall@10: Euclidean 0.088278 ± 0.000358; hyperbolic 0.089759 ± 0.000797. Hyperbolic is higher (favorable).
- hit@10: Euclidean 0.898148 ± 0.016679; hyperbolic 0.898148 ± 0.015126. Hyperbolic is equal (no improvement).

Training failures: 0/6. Test evaluation failures: 0/6.
Selected euclidean: training epoch 0.0941 ± 0.0612 s across 3 seeds.
Selected hyperbolic: training epoch 0.1687 ± 0.1140 s across 3 seeds.
Selected hyperbolic final-epoch training fraction clipped: 1.000000 ± 0.000000.
Nearly all training features hit the clipping threshold. Image radii are strongly constrained; this is not evidence that learned radius encodes taxonomy depth.
Total recorded head-training/validation run time across the grid: 9.6 s. Retrieval scoring time across selected successful runs: 0.3 s. These exclude setup, reporting, and feature extraction.

Hierarchical precision/recall/F1, per-level accuracy, tree distance, parent-subtree retrieval precision, and coarse-class radial plots are unavailable: no verified taxonomy source was supplied.

Prototype radius–depth correlation is not a meaningful test when all prototypes are leaves at the same taxonomy depth. It is unavailable here; internal-node prototypes were not trained.

The paper sections were not present in this workspace. The notebook follows the supplied decision-procedure description; section-by-section alignment remains pending.
