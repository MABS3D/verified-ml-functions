# Model Merging in the Essential Subspace

Longhua Li, Lei Qi, Qi Tian and Xin Geng, *Model Merging in the Essential Subspace*. [CVPR 2026 paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_Model_Merging_in_the_Essential_Subspace_CVPR_2026_paper.pdf) · [arXiv 2602.20208v2 and supplement](https://arxiv.org/abs/2602.20208v2)

The [Lean module](Lean/Essential.lean) follows the attached CVPR numbering for (1)–(17) and the companion appendices for (18)–(31).

| Equation | Lean declarations |
| --- | --- |
| (1) | `flattenedTask` indexes the flattened expert-minus-base update. |
| (2) | `taskMatrix` keeps the row and column structure. |
| (3) | `mergedWeights` adds a merged direction to the pretrained layer. |
| (4) | `svd_expected_error` proves the discarded SVD functional error under a general input law with integrable squared coordinates. |
| (5) | `activationShifts` computes the proxy inputs times the transposed update. |
| (6) | `coordinates` and `reconstruct_full` give the orthonormal factorization. |
| (7) | `topBasis` and `reconstruct` give the truncated factorization. |
| (8) | `esd_expected_error_centered` proves the eigenvalue-sum equality. `esd_expected_error_with_mean` gives the general identity with the discarded mean term. |
| (9) | `concatenateBasis` concatenates the bases horizontally. |
| (10) | `concatenateCoordinates` stacks the coordinate matrices. `concatenate_product` checks their product before orthogonalization. |
| (11) | `svdPart` describes thin SVD factors. `weightBasis` and `weightCoordinates` apply the component weights before SVD. |
| (12) | `polarFactor` drops the singular-value diagonal from the SVD product. |
| (13) | `mergedUpdate` multiplies the two polar factors. |
| (14) | `taskScale` uses each task's Frobenius norm relative to the task mean. |
| (15) | `dimensionScale` compares input-column Euclidean norms. |
| (16) | `layerScale` compares the merged norm within a layer type. |
| (17) | `finalLayer` applies the global and per-layer scales. |
| (18) | `svd_residual` proves the discarded part after subtracting the retained SVD. |
| (19) | `svd_activation` applies the residual factors to the input. |
| (20) | `svd_pointwise_error` computes the energy of the discarded activation. |
| (21) | `squaredEnergy_mulVec` proves the orthonormal sum-of-squares step used by `svd_pointwise_error`. |
| (22) | `svd_expected_error` interchanges finite sums and expectation. |
| (23) | `esd_residual` rewrites the residual in terms of the complementary projector. |
| (24) | `residualProjector_eq` identifies that projector from a complete basis split. |
| (25) | `esd_pointwise_error` gives the sum of discarded squared coefficients. |
| (26) | `esd_expected_second_moments` integrates those coefficients. |
| (27) | `centerShifts`, `shiftCovariance` and `pcaEigenpairs` specify centered PCA. `esd_expected_error_with_mean` uses the variance and mean identity for the discarded coordinates. |
| (28) | `esd_expected_error_centered` gives the centered form. |
| (29) | `gram_svd` derives the Gram factorization from orthonormal left factors. |
| (30) | `inverseGramRoot` gives the inverse-root factors for nonzero singular values. |
| (31) | `whitening_eq_polar` proves the full-column-rank whitening identity. |

| Location | Unnumbered formulas and conventions |
| --- | --- |
| §3.2 and Appendix B.1 | `retainedRank`, `pcaEigenpairs`, `polarizedCoordinates` and `finalLayer` give the rank budget, ordered PCA basis, scaling order and assembly. |
| §4 and Appendix C.1 | `HRMerge.mean` and `HRMerge.normalizedAccuracy` give absolute and expert-normalized means. The leave-one-out score averages the supplied held-out results. |
| Appendix B.3 | `averageNonmatrix` averages nonmatrix parameters. |
| Appendix C.2 | `alphaSearchInterval` and `selectGlobalScale` select the best supplied validation trial inside the published interval. |
| Appendices C.4–C.7 | `dimensionThenTaskCoordinates` gives the swapped scaling ablation. `scaledRetainedRank`, `polarizedExponent`, `svdEnergyRetention` and `esdEnergyRetention` give the rank, exponent and energy formulas. |

The discarded mean term vanishes when the input law has zero mean along the discarded activation directions. Centering the PCA covariance alone can leave a nonzero mean term in the original predictions. Whitening through an ordinary inverse square root requires a full-column-rank factor.

[PyTorch kernels](pytorch/essential.py) compute covariance, PCA factors, polarized scaling, thin-SVD polar factors and the error diagnostics. The eigenvalue weighting uses the retained eigenvalues along matching columns and rows. [Tests](tests/test_essential.py) check both error identities, whitening, and layer grouping.
