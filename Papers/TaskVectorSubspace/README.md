# A Broader Look at Model Merging

Sin-Han Yang et al., *A Broader Look at Model Merging: Rethinking Implicit Regularization Induced by Task Arithmetic*. [arXiv 2610.07990v1](https://arxiv.org/abs/2610.07990v1)

| Equation | Lean declarations in [Subspace.lean](Lean/Subspace.lean) |
| --- | --- |
| (1) | `taskVector`, `direction` and `taskWise` give task subtraction and weighted initialization. `merge_displacement_in_span` proves the affine-span constraint. |
| (2) | `globalWise` and `global_as_taskWise` give the single-coefficient case. |
| (3) | `layerWise` computes each layer with its own task coefficients. |
| (4) | `layerWiseEmbedded` and `embedded_eq_layerWise` give the full-space sum and its layer projection. |

| Location | Unnumbered formulas and conventions |
| --- | --- |
| §§2–3 | `naiveScales`, `selectDiagonal`, `diagonal_eq` and `auxiliaryFraction` state the baselines and auxiliary split. `weightStep`, `subspaceGradient`, `subspaceStep` and `meanTaskLoss` give the full and coefficient-space updates. The gradient inputs are supplied by the loss model. |
| §4.1, Figure 4 and Table 2 | `gdDisplacement`, `projectedUpdate`, `orthogonalUpdate`, `orthogonalUpdate_in_kernel`, `trajectoryCoordinates`, `decomposition` and `displacementRatio` give the projection and diagnostics. Basis coordinates require an orthonormal basis for the stated dot-product projection. |
| §4.2 and Appendix C.5 | `sampleSpace`, `randOptCandidate_mem`, `downhillDirection`, `visionRandOptRadii`, `languageRandOptRadii`, `topScored` and `sampleWinRate` give the S-RandOpt region and selection. |
| Appendices A.6–A.7 | `checkpointedBackwardCost`, `activationElementsPerLayer`, `logitElements`, `effectiveBatch`, `visionGrid`, `languageGrid` and `loraDelta` give the efficiency and search formulas. The standard optimizer state and per-example gradients are supplied externally. |
| Appendix B.1 | `coefficientCount` counts the task-layer coefficients. |
| Appendix C.1 | `boWarmup`, `boBudget` and `subspaceBest` state the warmup, trial count and reported best score across coefficient searches. |
| Appendix D.2 | `l2SP` and `regularizedLoss` implement the penalty about the starting checkpoint. |
| §5.4 and Appendix D.3 | `entropy`, `jensenShannon`, `softLabel`, `hardLabel` and `pseudoLabelLoss` give the three test-time objectives. |

[PyTorch kernels](pytorch/subspace.py) implement layer and task merges, the projected gradient, rank-aware projection, bounded S-RandOpt sampling, and adaptation losses. [Tests](tests/test_subspace.py) compare the coefficient gradient against autograd and check rank-deficient projection and sample bounds.
