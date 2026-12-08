# Evaluating Epistemic Uncertainty: Beyond OOD Detection and Active Learning

[Versioned source](https://arxiv.org/abs/2607.14817v2) · [Equation anchors](https://arxiv.org/html/2607.14817v2)

[Lean Evaluation](Lean/Evaluation.lean) · [PyTorch](pytorch/evaluation.py) · [Tests](tests/test_evaluation.py)

The catalog pins the attached PDF checksum. The 62 displayed groups below use the versioned HTML anchors, including unnumbered displays and appendices.

## Equations

| Source anchors | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| S3.E1–3 | Bayes acts and realized/posterior loss components | `isBayesAct`, `expectedLoss`, `realized`, `regret_nonneg`, `posteriorComponents` | `classification_components`, `posterior_components`, `regression_components` |
| S3.E4–6, S4.E7–8 | Coverage, thresholds and risk/regret areas | `coverage`, `selective`, `generalized`, `threshold`, `area` | `conditional_risks`, `risk_regret_curve`, `normalized_areas` |
| S4.E9–11 | Constrained oracle and weighted surface | `objectiveCoverage`, `weightedScore`, `weighted_score_identity`, `multiplier_threshold` | `weighted_oracle_score`, `oracle_surface`, `feasible_frontier` |
| S4.E12–13, A2.E18–23 | Acquisition batch, EER, BALD and mean learning curve | `finalRisk`, `batchObjective`, `errorReduction`, `bald`, `learningCurveMean` | `error_reduction`, `bald`, `learning_curve_mean`, `gaussian_scores` |
| A1.Ex1–6, A1.Ex12 | Log, Brier and zero-one decompositions and log MI | `logComponents`, `extendedLogRegret`, `log_risk_split`, `brierLoss`, `brierComponents`, `classificationComponents`, `zero_one_split`, `mutual_eq_mean_kl` | `classification_components`, `posterior_components` |
| A1.Ex7–11 | Regression loss decompositions | `squaredComponents`, `squared_loss_split`, `absoluteRisk`, `absoluteRegret`, `betweenMedians` | `regression_components` |
| A2.E14–17 | OOD operating point, likelihood ratio, cost and AUROC | `detectionRates`, `likelihoodRatio`, `detectionCost`, `pairwiseAUROC` | `likelihood_ratio`, `ood_detection_metrics` |
| A2.Ex13–14 | Synthetic regression and Gaussian model | `radialFeature`, `rossellini`, `observationVariance`, `linearPosteriorPrecision`, `posteriorPrediction`, `gaussianBald`, `retrainedExpectedRegret` | `radial_features`, `rossellini`, `observation_variance`, `linear_posterior`, `gaussian_scores` |
| A3.E24–28, A3.Ex15–31 | Three dual formulations, selective constraints and equivalent scores | `objectiveCoverage`, `objectiveRisk`, `objectiveRegret`, `selective_constraint`, `lagrangian`, `multiplierScore`, `multiplierParameters`, `multiplier_range`, `multiplier_threshold`, `pointwise_lagrange_minimum` | `feasible_frontier`, `conditional_risks`, `lagrangian_threshold`, `weighted_oracle_score` |
| A4.E29–30, A4.Ex32 | Attainable surfaces and normalized one-sided distance | `surfaceScore`, `oneSidedDistance`, `invertedGenerationalDistance`, `normalizePoint`, `normalizedMetric`, `weighted_score_identity` | `oracle_surface`, `achievable_surface`, `igd_plus`, `normalized_pareto_gap` |

## Implementation details

The PyTorch curves integrate the expected prefix order within each tied-score group. Log, Brier and zero-one loss use the full annotator law. Absolute loss uses the first weighted median on discrete support; the interval-integral and between-medians formulas are expressed in Lean for the accompanying continuous case.

The finite Lagrangian proof checks pointwise optimality and the multiplier transformation. The population formulation uses the paper’s existence and duality conditions. The IGD-plus implementation streams the exact finite distances and the evaluation leaves normalized scores undefined if the reference denominator vanishes.

## Inline formulas and appendix calculations

| Source | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| Appendix A | Brier decomposition and posterior variance of the squared-loss Bayes act | `brier_loss_split`, `squared_loss_split`, `posterior_squared_regret` | `classification_components`, `posterior_regression_components` |
| Appendix B.1 | Likelihood-ratio cost threshold, rates and FPR at 95% TPR | `extendedLikelihoodRatio`, `detectionThreshold`, `detectionRates`, `randomizedThreshold`, `randomized_coverage` | `likelihood_ratio`, `detector_cost_threshold`, `ood_detection_metrics`, `false_positive_at_tpr` |
| Appendix B.2 | Retrained risk under independent labels for a selected batch | `independentLabelLaw`, `batchLearningObjective`, `errorReduction` | `batch_learning_objective`, `error_reduction` |
| Appendix B.3 | Synthetic regression, ridge-fit ground truth, restricted density and selection overlap | `originalRossellini`, `ridgeTargetLoss`, `rosselliniTrainingDensity`, `rosselliniDeploymentDensity`, `jaccard` | `rossellini`, `ridge_target_weights`, `rossellini_densities`, `linear_posterior`, `gaussian_scores`, `jaccard` |
| Appendices C–D | Fixed-coverage optimum and coverage multiplier for the selective formulations | `fixed_coverage_minimum`, `selectiveCoverageMultiplier`, `multiplierParameters` | `acceptance_at_coverage`, `selective_coverage_multiplier`, `lagrangian_threshold`, `oracle_surface` |

Boundary ties share a single acceptance probability. The density routine uses the well endpoints supplied by the caller and the paper's 2% attenuation on that interval.

Appendix B.3 includes the radial basis, synthetic target, heteroscedastic variance, posterior mean, BALD and one-step Gaussian error reduction. The empirical protocols consume supplied predictions and labels.
