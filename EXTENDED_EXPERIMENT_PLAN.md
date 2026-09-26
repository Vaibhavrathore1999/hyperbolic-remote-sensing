# Preregistered extension plan

This file fixes the extension protocols before their test results are read. All image experiments reuse the existing frozen ViT cache. Negative, null, divergent, and mixed outcomes remain in the outputs.

## 1. Published hierarchy and hierarchy-aware tasks

- Use the 11-coarse/45-fine labeling in Table 1 of Li et al., *Applied Sciences* 12(17):8705 (2022), DOI 10.3390/app12178705.
- Describe it as a published, author-defined labeling, not an original NWPU taxonomy or universal standard. Root, coarse class, and leaf form three levels.
- Re-evaluate existing equal-width checkpoints with hierarchical metrics. Then train matched dimension-128 Euclidean-cosine and hyperbolic (c=0.1, clip radius 1) heads with coarse and leaf prototype banks, optimizing `leaf CE + 0.5 × coarse CE` for 30 epochs and seeds 0, 1, 2.

## 2. Low-shot study

- Use nested balanced subsets of 4, 21, 42, and 105 images per class (about 1%, 5%, 10%, and 25% of the existing 420-per-class training split). Subsets use seed 2026; optimization seeds are 0, 1, 2.
- Compare dimension-128 Euclidean cosine and hyperbolic c=0.1, clip radius 1 for 30 epochs. Report flat, hierarchical, and retrieval metrics. Reuse the existing 100% reference where definitions match.

## 3. Curvature, clipping, and flat-distance controls

- At dimension 128, train hyperbolic heads for c in {0.01, 0.03, 0.1, 0.3, 1.0} and clip radius in {0.25, 0.5, 1, 2, 4}, three seeds, 30 epochs.
- Train the flat limit control `clip(z,r) → -2||z-p||` for all five radii and three seeds; keep the existing cosine baseline.
- Select using mean final-epoch validation top-1 across three successful seeds. Test only selected settings.

## 4. Long-tail study

- Keep validation/test balanced. Use maximum 420 training images per class and imbalance ratios 10 and 50 with an exponential schedule over one fixed random class-frequency ordering (seed 2026).
- Compare Euclidean cosine with the validation-selected flat-distance and hyperbolic settings. Train 30 epochs with three seeds. Report overall/macro accuracy, many/medium/few accuracy, hierarchical metrics, retrieval, and class accuracy versus training count.

## 5. Synthetic tree mechanism

- Generate a fixed balanced tree and exact shortest-path distances.
- Fit equal-dimensional Euclidean and Poincare node embeddings using identical budgets and seeds 0, 1, 2.
- Evaluate held-out pairwise stress, Spearman correlation, and parent-subtree retrieval. Label this as a constructed mechanism test, not remote-sensing evidence.

## Reporting rules

- Report mean and sample standard deviation across seeds, including failures and per-seed CSVs.
- Keep original results unchanged. Store extensions under `results/extensions/` and `figures/extensions/`.
- Do not claim statistical significance from three optimization seeds.
