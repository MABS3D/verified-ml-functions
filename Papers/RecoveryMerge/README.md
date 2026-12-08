# Large-scale Model Merging via Recovery-aware Task Weighting

Kaiyang Li et al., *Large-scale Model Merging via Recovery-aware Task Weighting*. [arXiv 2611.33315v2](https://arxiv.org/abs/2611.33315v2)

[RaTW](Lean/Ratw.lean) contains recovery scores, selection, and evaluation. [Reconstruction](Lean/Recon.lean) contains the native aggregation rules and the weighted fitting systems.

| Equation | Lean declarations |
| --- | --- |
| (1) | `recoveryCount`, `recoveryScore` and `flooredRate_pos` give the paired count and positive floor. |
| (2) | `recoveryWeights`, `recoveryWeights_sum`, `recoveryWeights_zero` and `recoveryWeightRatio` give the mean-one weight map, uniform case and ratios. |
| (3) | `reconstructionObjective` and `isReconstructionMinimizer` give the per-unit weighted argmin condition. |
| (4) | `fitError` and `regMeanGram` give the trace and shrunk activation Gram. |
| (A1) | `aggregate` applies the native output scale after the weighted processed sum. |
| (A2) | `vectorNorm` and `fisherTaskCoefficient` give the optional inverse-norm normalization. |
| (A3) | `fisherMass`, `fisherDenominator`, `fisherMerged` and `fisher_eq_base_plus_update` give the weighted numerator, denominator and equivalent update form. |
| (A4) | `tiesDisjointSum` weights the sign-consistent entries. |
| (A5) | `tiesSupportMass`, `tiesContributionMean` and `tiesDisjointMean_eq` use the actual support mass and its zero case. |
| (A6) | `thinSVD`, `tsvRank`, `tsvConcatenatedLeft`, `tsvConcatenatedRight` and `padRank` give the retained factors and native padding. |
| (A7) | `polar` and `tsvWeighted` apply the polar-factor blocks with the task weights on their singular values. |
| (A8) | `isoRanks` gives the common and specific ranks using nearest rounding with even ties. |
| (A9) | `isoResidual` and `thinSVD` give the projected task residual and its SVD form. |
| (A10) | `isotropicSingularValue` averages the retained values over the native rank. |
| (A11) | `isotropicBlock` gives the common and task-specific blocks with the shared scalar. |
| (A12) | `isoWeighted_as_contributions` proves the equivalence that keeps the common block once under mean-one weights. |
| (A13) | `prefixExpertInputs`, `regMeanGram` and `fitError_translate` cover the merged-prefix input and full-weight form. |
| (A14) | `lotError`, `gramMatrix` and `solveRight` give the LOT objective and right solve. |
| (A15) | `wudiError`, `wudiGram` and `wudiInitial` give the normalized quadratic and initial sum. |
| (A16) | `aceCorrection`, `aceLHS`, `aceRHS`, `aceDirectionCorrection` and `aceCorrectedOutput` give the corrected system and gated spectral update. |
| (A17) | `fitError` gives the general trace fitting term in its native coordinates. |
| (A18) | `quadraticObjective` and `ridgePenalty` keep the anchor penalty outside the task-weighted sum. |
| (A19) | `normalMatrix`, `normalTarget`, `normalResidual_eq`, `rightSolve_spec` and `rightSolve_unique` give the normal equation and verify the solve when the relevant inverse exists. |
| (A20) | `accuracyGap_from_counts` relates the mean accuracy difference to both discordant counts. |

| Location | Unnumbered formulas and conventions |
| --- | --- |
| Figure 2 and Algorithm 1 | `dfStat`, `daStat`, `anchoredUnit`, `evaluatedTrials`, `reforgeRound` and `refinementRounds` encode the two statistics, deployment scaling, and the per-round reference and anchor. The optimizer supplies proposals and receives feedback. |
| Appendix A.1 | `weightedTaskMean` gives the nonmatrix TSV-M and ISO-CTS fallback. The TIES functions take the native unweighted sign-consistent entries. |
| Appendices A.2–A.3 | `shrinkGram_commutes`, `lotNormGram`, `lotNormObjective`, `lotNormSolution`, `rowCentered`, `aceHeterogeneity`, `aceScale`, `aceS`, `aceH`, `aceCoreError`, `aceNonMatrix` and `weightedEnergy_zero` give the native normalization, covariance corrections and positive reweighting identity. `anchoredUnit` applies segment scales to copied or solved updates. |
| Appendix B.2 and Tables A3–A4 | `nativeGridCounts`, `clipCandidateCounts`, `selectClipConfiguration`, `encoderSegment`, `clipRoundTrials`, `clipRefinementScales`, `clipRefinementRidges` and `clipRefinementGamma` give the grids, budgets and selection with canonical native order. |
| Appendices C.1–C.3 | `meanAndTail20`, `fixedTailGain`, `fixedHeadGain`, `pairedBootstrapGain`, `percentileInterval`, `tailLift` and `tailResponse` cover the metrics, fixed-versus-recomputed ranks and paired resampling. Stored predictions and bootstrap draws are inputs. |
| Appendices C.4–C.5 | `referenceErrorSignal`, `accuracyGapSignal`, `labelFreeSignal`, `metaGPTWeights` and `nanWeights` cover the comparison signals. The label-free KL uses floored softmax probabilities in the expert-to-reference direction. |
| Appendix D | `refinementRounds` can recompute scores at each selected checkpoint or use a constant recovery callback for the fixed-score ablation. |
| Appendix E | `continuousRecoveryCount`, `continuousScore_binary`, `flooredRate_of_le_one`, `vlmCandidateCounts`, `vlmRoundTrials`, `vlmRefinementScales`, `vlmRefinementRidges` and `halfSelectionGap` cover the continuous extension, discrete search and split-stability metric. |

The matrix formulas use supplied SVD factors and reconstruction statistics. Singular systems use the native pseudoinverse convention where applicable. ACE includes its nonsymmetric correction. WUDI's finite-step Adam solve is represented by its fitting objective and initialization.

[PyTorch kernels](pytorch/recovery.py) implement recovery and weighting, spectral aggregation, linear reconstruction, the ACE correction and paired evaluation. [Tests](tests/test_recovery.py) check the weighted denominators, ridge equation, common block and bootstrap pairing.
