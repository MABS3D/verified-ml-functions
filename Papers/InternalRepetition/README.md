# Internal Data Repetition Destroys Language Models

Jessica Chudnovsky, Joshua Kazdan et al., *Internal Data Repetition Destroys Language Models*. [arXiv 2606.24998v1](https://arxiv.org/abs/2606.24998v1)

[Internal.lean](Lean/Internal.lean) covers the budget and scaling formulas. [Regression.lean](Lean/Regression.lean) covers the repeated-sample linear model and the appendix derivation.

| Equation | Lean declarations |
| --- | --- |
| (1) | `trainingTokens` and `denseTrainingCompute_eq` derive the training compute from the fixed token budget. |
| (2) | `targetRepeatedPool`, `repeatedPool_at_tenth` and `targetRepeatedPool_mul` give the nominal repeated-pool size. |
| (3) | `gaussianLoss`, `gaussianPeakRepeats`, `gaussianLoss_max_at_center` and `log10_peak` give the fit and its peak in repeat counts. |
| (4) | `fittedRepeatsByParameters` and `fittedPoolByParameters` give the two parameter-count fits. |
| (5) | `fittedRepeatsByCompute` and `fittedPoolByCompute` give the two FLOP-count fits. |
| (6) | `reportedNoRepetitionLoss` instantiates the calibrated reference loss. |
| (7) | `equivalentCompute`, `computeEquivalentGain` and `computeEquivalentLoss` give the inverse curve and ratios. `equivalentCompute_inverse`, `equivalentCompute_antitone` and `reference_gain_one` check the inverse and its calibration domain. |
| (8) | `Rows`, `expandedRows_card`, `duplicateCov` and `conditionalNoiseCovariance` give the repeated covariance blocks. `expanded_observed_gram` and `expanded_noise_gram` prove the distinct linear and squared copy-count factors. |
| (9) | `conditionalTrainRisk`, `conditionalTrainRisk_from_trace` and `conditionalTrainRisk_of_second_moment` give the expected train loss under the conditional second moments. |
| (10) | `conditionalTestRisk` and `conditionalTestRisk_from_trace` give the expected test loss with isotropic independent test features. |

| Location | Unnumbered formulas and protocols |
| --- | --- |
| §§3–4.2 | `targetNonRepeatedTokens`, `actualRepeatedFraction`, `relativeLossIncrease`, `relativePeakProminence` and `selectWorstPool` give the fresh budget, realized fraction, observed loss lift and grid peak. |
| §§4.3–4.5, Appendices E and G | `logGapElasticity` and `gain_gt_one_iff` give the log-gap sensitivity and the interpretation of gain above one. `excessTestLoss`, `sampleEfficiency` and `populationTestLoss` give the simulation diagnostics. The clean matching budget is supplied by the reference experiment. |
| Appendix B | `embeddingParameterBudget` counts the input embedding and untied output head. |
| Appendix C | `withEOSLength`, `selectDocumentPools` and `tokenPrefix_bounds` give per-document token counts, disjoint slices of the shuffled order and the overshoot bounds when the stream has sufficient tokens. |
| Appendix D | `noiselessLabels`, `ols`, `ols_decomposition`, `hatMatrix`, `hat_idempotent`, `residual_from_alias`, `duplicateCov_trace`, `trace_hat_covariance`, `aliasCovariance_repeated` and `integral_quadraticEnergy_eq_trace` give the intermediate identities between the model and the two risk formulas. `trainRiskFromData` and `testRiskFromData` instantiate the compressed inverse with the observed Gram. |
| Appendix F | `fractionalGaussian` uses the relative-loss form and parameterizes its center by repeat count. `logLossFitObjective`, `reportedOvertraining` and `completedSweepCount_eq` give the log-space fit objective and the completed sweep count. |

The compute inverse assumes a positive calibration scale, exponent and loss above the fitted floor. The OLS risk uses an invertible observed Gram and the conditional covariance in (8). The appendix proofs describe the algebra under those moments. The location and shape of peaks across the reported numerical settings are empirical fits.

[PyTorch kernels](pytorch/internal.py) implement the budget, compute calibration, expanded and compressed covariance formulas and full-rank least-squares calculations. [Tests](tests/test_internal.py) compare both conditional risks to explicit expanded matrices.
