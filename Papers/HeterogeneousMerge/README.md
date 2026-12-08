# Rethinking Heterogeneous LLM Merging

Jiahe Fan et al., *Rethinking Heterogeneous LLM Merging: A Weighted Model Averaging Perspective*. [arXiv 2607.18026v1](https://arxiv.org/abs/2607.18026v1)

The [Lean module](Lean/Heterogeneous.lean) covers the evaluation rules and tensor adaptation for the union and intersection protocols.

| Equation | Lean declarations |
| --- | --- |
| (1) | `unionMerge` applies the expansion operator and `expandMatrix` gives its zero-filled matrix case. |
| (2) | `interpolate` and `unionMerge` mix the expanded source and the larger model. |
| (3) | `intersectionMerge` applies the truncation operator and `truncatePrefix` gives its tensor rule. |
| (4) | `intersectionMerge` mixes the small anchor and the truncated model. |
| (5) | `selectByLoss`, `selectByLoss_spec` and `selectedCheckpoint` implement and verify union selection. |
| (6) | `selectByLoss` applies to intersection loss on its own grid. |
| (7) | `unionMerge` gives the large-space interpolation. |
| (8) | `intersectionMerge` gives the small-space interpolation. |
| (9) | `unionStableRegion` gives the two reported open endpoint neighborhoods. |
| (10) | `unionCollapseRegion` gives the reported union middle region. |
| (11) | `intersectionStableRegion` gives the reported small-coefficient neighborhood. |
| (12) | `intersectionCollapseRegion` gives the reported remaining open interval. |
| (13) | `slotIndex` implements the floor and `slotEmbedding` verifies that slots fit and are distinct. |
| (14) | `expandMatrix_copy` and `expandMatrix_zero` prove mapped copying and zero filling. |
| (15) | `swigluMLP` applies SiLU to the gate projection before multiplying by the up projection. |
| (16) | `residualBlock` gives the pre-normalized residual update. |
| (17) | `insertedBlock_identity` and `swigluMLP_zero_down` prove the stated zero-branch cases. |
| (18) | `layerNorm` uses the population mean and variance with gain and bias. |
| (19) | `union_anchor` proves the expanded-anchor form. |
| (20) | `truncatePrefix_overlap` proves the prefix slice entry by entry in any tensor rank. |
| (21) | `intersection_anchor` proves the small-anchor form. |
| (22) | `intersection_lipschitz` proves the norm bound under a local Lipschitz hypothesis at the small anchor. |

| Location | Unnumbered formulas and conventions |
| --- | --- |
| §§3–4 | `interpolate_zero` and `interpolate_one` give the anchors. `unionGrid` and `intersectionGrid` encode the published grids. `searchGrids_in_stable_regions` checks the grid points against the reported intervals. |
| §6.2 and Appendix C | The interval partitions are empirical. The Lean disjointness theorems check their endpoints. `targetOnlyScaling` and `matchedNoise` express the perturbation controls. |
| Appendix B.1 | `wholeHeadSlot` maps contiguous query or key-value head coordinates. `normalizationScales`, `widthNormScale`, `attentionScale` and `rmsNorm` cover neutral gains, optional width compensation, attention scaling and RMS normalization. |
| Appendix B.2 | The target schema chooses matched tensors, the retained depth and the tied embedding. The prefix rule has an explicit fallback for entries beyond the overlap. |

[PyTorch kernels](pytorch/heterogeneous.py) implement semantic-axis expansion, prefix truncation, interpolation, normalization and grid selection. Callers supply the architecture's axis grouping and tied-parameter metadata. [Tests](tests/test_heterogeneous.py) exercise slot placement, ratio selection and the zero residual branch.
