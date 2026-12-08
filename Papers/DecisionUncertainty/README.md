# Interpretable attribution of decision-relevant uncertainty in AI

[Versioned source](https://doi.org/10.1038/s42256-026-01340-7)

[Lean VerifiedLimits](Lean/VerifiedLimits.lean) · [Lean Attribution](Lean/Attribution.lean) · [PyTorch](pytorch/attribution.py) · [Tests](tests/test_attribution.py)

The catalog pins the PDF checksums. The equations below use the publisher’s labels.

## Equations

| Source anchors | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| HTML.math1–4, HTML.math7 | Reward law and finite latent coordinates | `softThompson`, `linearNode` | `standard_pca`, `karhunen_loeve`, `soft_thompson` |
| HTML.math5–6, HTML.math11 | Decision value and variability bound | `policyValue`, `decision_value_bound`, `value_diff_le_l1` | `policy_values`, `decision_value_variation` |
| HTML.math8–9 | Coefficient variance and analytical Sobol indices | `polynomialVariance`, `sobol_first_order`, `totalOrder`, `interactionFraction` | `sobol_indices` |
| HTML.math10 | Additive log-ratio link | `additiveLogRatio`, `inverseLogRatio` | `additive_log_ratio`, `inverse_log_ratio` |
| HTML.math12–13 | Variance after resolving a subset of modes | `conditionedExpansion`, `residualValueVariance` | `policy_value_curve` |
| Supplement T1–T7 | Convergence, softmax and decision guarantees | `pce_error_tendsto_zero`, `sobol_convergence_from_L2`, `softmax_positive`, `softmax_sums_to_one`, `uncertainty_propagation`, `softmax_lipschitz`, `softmax_shift_invariant`, `value_diff_le_l1` | `sobol_indices`, `soft_thompson`, `decision_fragility`, `decision_value_variation` |
| Supplement S1–S4 | Sparse recovery and fidelity bounds | `bestSparseTail`, `normalizedDesign`, `sparseRecoveryBound`, `sparseSampleRate`, `basisEnvelope`, `fidelityBound`, `deltaSobolBound` | `design_coherence`, `sparse_recovery_bound`, `sparse_sample_rate`, `coefficient_fidelity_bound`, `sobol_delta_bound` |
| Supplement S5–S8 | Trajectory and subtrajectory losses, ALR, sparse PRESS | `trajectoryBalance`, `subtrajectoryBalance`, `additiveLogRatio`, `correctedLOO`, `hyperbolicDegree`, `empiricalMoment`, `momentMatrix`, `isOrthonormal` | `trajectory_balance`, `subtrajectory_balance`, `additive_log_ratio`, `corrected_loo`, `hyperbolic_indices`, `marginal_polynomials`, `sparse_fit` |
| Supplement S9–S10 | Decision fragility, sensitivity, training controls | `totalVariation`, `fragility`, `trainingNoiseFraction`, `shapleyWeight`, `shapleyEffect` | `decision_fragility`, `training_noise_fraction`, `shapley_effects`, `linear_gaussian_shapley`, `coefficient_bootstrap` |

## Implementation details

The publisher HTML anchors below cover the displayed mathematical notation. The supplementary table follows the official appendix. [Supplementary information](https://static-content.springer.com/esm/art%3A10.1038%2Fs42256-026-01340-7/MediaObjects/42256_2026_1340_MOESM1_ESM.pdf)

The Lean proofs of T1–T7 are adapted from the authors’ MIT-licensed source and use the repository softmax and Mathlib. The recovered Sobol convergence uses common support and positive reference variance. The sparse recovery rate is conditional on the basis and incoherence hypotheses of the supplement. [Authors’ Lean source](https://github.com/supermanG/pce-uncertainty-attribution/blob/924d41f97bb3366851126e8e7efa97865fa904e4/lean/PCESurrogate.lean)

The PyTorch sparse path uses OMP and applies the PRESS correction to fitted residuals, as in the released estimator. Basis construction returns an explicit conditioning flag for each marginal. Dependent modes use coalition conditional variances in the Shapley calculation.

Supplement §§S3.7–12 also include `gaussianCRPS`, `mahalanobisSquared`, `wienerEigenvalue`, `wienerBasis`, `wienerApproximation` and `linearNode`. The tests use held-out synthetic basis observations, Gaussian covariances and analytic policy controls.

## Inline formulas and appendix calculations

| Source | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| Supplement §S2 | Restricted-isometry condition and its sparse-recovery threshold | `normalizedDesign`, `restrictedIsometry`, `recoveryIsometryThreshold`, `sparseRecoveryBound` | `restricted_isometry_constant`, `design_coherence`, `sparse_recovery_bound` |
| Supplement §§S3.2–S3.4 | One expansion per ALR coordinate, inverse simplex map and mean Sobol effects | `surrogatePolicy`, `meanActionSobol`, `momentMatrix` | `fit_policy_surrogate`, `predict_policy_surrogate`, `mean_action_sobol` |
| Supplement §§S3.6–S3.8 | Distance correlation, held-out errors, empirical CDFs, KS and calibration | `doubleCenteredDistance`, `distanceCorrelation`, `relativeMultioutputMSE`, `maximumMeanSquaredError`, `empiricalCDF`, `kolmogorovSmirnov`, `predictionIntervalCoverage`, `predictionIntervalWidth` | `distance_correlation`, `held_out_error`, `kolmogorov_smirnov`, `gaussian_calibration` |
| Supplement §§S4.1–S4.2 and S5 | Fraction of the best value, Matérn covariance, latent modes and soft Thompson selection | `withinBestFraction`, `maternFiveHalves`, `karhunenLoeve`, `softThompson` | `contestedness`, `matern_five_halves`, `karhunen_loeve`, `contention_policy` |

Held-out relative MSE uses total output variance as the normalizer. The RIP calculation enumerates supports of the requested order in a finite design. The sparse-recovery result remains conditional on its stated premises.
