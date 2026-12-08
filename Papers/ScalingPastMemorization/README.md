# Scaling Past Memorization

Bradford Levy and Humzah Merchant, *Scaling Past Memorization*. [arXiv 2612.03106v1](https://arxiv.org/abs/2612.03106v1)

[Scores.lean](Lean/Scores.lean) covers the controlled experiment and membership laws. [Cutoffs.lean](Lean/Cutoffs.lean) covers the observational designs and training-ratio calculations.

| Equation | Lean declarations |
| --- | --- |
| (1) | `expectedNextTokenAccuracy` averages the assigned next-token probabilities from the second token onward and reports points on the 0–100 scale. `maskedExpectedAccuracy` supports the numeric outcomes. |
| (2) | `probabilityGain` subtracts the paired zero-exposure correction. `probabilityGain_zeroExposure_sum` verifies the resulting centering. |
| (3) | `fullPowerLaw` gives the four-factor fit. `fullPowerLaw_doubling_size` checks the multiplicative doubling factor. |
| (4) | `beforeAfterModel` gives the regression row and `beforeAfter_model_change` verifies the post-minus-pre contrast. |
| (5) | `staggeredModel` gives the stacked regression row. `staggeredModel_twoByTwo` verifies the switcher–control contrast in the two-period case. |
| (6) | `centeredLogRatio`, `centeredLogRatio_eq`, `scaledBeforeAfter` and `scaledStaggered` give cohort centering and its interaction with the post indicator. `offsetDoublings` and `offset_cancels_linear_gap` give the zero of the fitted linear gap. |

| Location | Unnumbered formulas and protocols |
| --- | --- |
| §3.1, Figure 3 and Table 1 | `completedExposures`, `exposureLag`, `trainingProgress`, `referenceAdjustedPercent`, `minKScore`, `auroc` and `aucLift` give the lags, normalized exposure timing, Min-K and AUROC contrasts. Min-K probability inputs are positive. |
| §3.3 and Table 2 | `sizeVolumeLaw`, `exposureFixedLaw`, `exposureLagLaw`, `residualSquares`, `fitR2` and `controlledEndpointCount_eq` cover the reduced fits and objective. `elasticityDoublingPercent`, `lagChangePercent`, `equivalentLagMultiplier_pow` and `exposureOffset_cancels` give the reported transformations. The lag factor uses one plus the lag, including in the comparison between 50B and 100B tokens. |
| §§4.1–4.2 and Figures 4–7 | `cosineSimilarity`, `highSimilarity`, `lastEligibleTokens`, `coverageDecile`, `articlePeriod`, `qualifiesAsControl`, `post_finishes_before_control`, `eventMonth`, `eventStudyModel` and `symmetricInterval` cover matching, outcome selection, cohort timing and the plotting formula. |
| §4.4 and Tables 7–10 | `trainingRatio`, `weightedGeometricMean` and `offsetDataMultiplier` give the scale, the cohort geometric normalization and the factor implied by the fitted slope. |
| Appendix A | `membershipDetected`, `membershipOdds`, `probabilityFromOdds` and `odds_round_trip` give the threshold outcome and the nonlinear odds fit. |
| Appendices B–C | `coverageModel`, `beforeAfterFromMeans`, `clusterScore`, `clusterMeat`, `twoWayMeat` and `sandwich` cover interactions, before–after contrasts and cluster-score sandwich algebra. Critical values and finite-sample adjustments are external inputs to the inference protocol. |
| Appendix D | `computeEquivalentTokens`, `gpt4EstimatedRatio`, `gpt4oEstimatedRatio` and `appendixD_ratios` verify the numerical ratios from the appendix's assumed active counts and compute. |

The offset result is algebra for a fitted linear interaction. Its application beyond the observed training ratios requires the extrapolation described in §4.4. The before–after and staggered rows accept fitted coefficients and fixed effects from the data.

[PyTorch kernels](pytorch/scaling.py) evaluate the scores, fitted laws and cutoff interactions. They also implement the uncorrected one- and two-way cluster sandwich. [Tests](tests/test_scaling.py) check masked token alignment, zero-exposure centering, AUROC tie handling and the cluster calculation.
