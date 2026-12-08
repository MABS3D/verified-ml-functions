# Uncertainty as Feature Gaps: Epistemic Uncertainty Quantification of LLMs in Contextual Question-Answering

[Versioned source](https://arxiv.org/abs/2510.02671v1) · [Equation anchors](https://arxiv.org/html/2510.02671v1)

[Lean FeatureGaps](Lean/FeatureGaps.lean) · [PyTorch](pytorch/feature_gaps.py) · [Tests](tests/test_feature_gaps.py)

The catalog pins the attached PDF checksum. The 24 displayed groups below use the versioned HTML anchors, including unnumbered displays and appendices.

## Equations

| Source anchors | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| S3.Ex1, S3.E1, A1.Ex3–4 | Forward and reversed uncertainty decompositions | `uncertainty_split`, `crossEntropy_split` | `uncertainty_split` |
| S3.E2 | Steering objective and minimizing direction | `steeringRisk`, `isOptimalSteering` | `steering_risk` |
| S3.Ex2, A1.Ex5–17 | Vocabulary head, partition, KL, and final norm bound | `projection`, `partition`, `logPartition`, `log_softmax`, `log_partition_le`, `kl_softmax_expansion`, `kl_softmax_bound`, `projection_kl_bound` | `projection_gap` |
| S3.E3, S4.E7 | Feature gap and scaled coefficients | `featureCombination`, `feature_gap_expanded`, `scaled_gap`, `score`, `fitLoss` | `feature_gap`, `ensemble_logit`, `weight_loss` |
| S4.E4–6 | Contrast matrices, principal directions, layer score | `contrastiveRows`, `principalDirection`, `projectedCoefficient`, `rejectionRatio` | `contrastive_directions`, `token_coefficients`, `rejection_ratio`, `select_feature_layers` |

## Implementation details

Appendix A.1 uses the reversed cross-entropy direction in its comparison, and the kernels expose both directions. The Appendix A.2 inequality is proved with a finite log-partition comparison under the coordinate operator-norm bound.

The numerical feature pipeline defaults to centered PCA with sign aligned to the paired mean difference. It selects a layer by PRR, pools observed generation tokens, and evaluates the three learned scalar weights.

## Inline formulas and appendix calculations

| Source | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| §2.3 | Strict joint ranking objective and empirical conditional AUROC | `pairRankingObjective`, `conditionalAUROC` | `pair_ranking_objective`, `uncertainty_auroc` |
| §§3.4 and 4.1 | Sum of residual layer outputs and feature gaps on the full and restricted direction sets | `residualState`, `layeredRepresentation`, `layered_feature_gap`, `restrictedFeatureGap`, `restrictionError` | `layered_representation`, `gap_norms` |
| §4.2 and Appendix A.2 | Projected coefficients, rescaling and directional log-partition derivative | `projectedCoefficient`, `scaled_gap`, `log_partition_directional_derivative`, `projection_kl_bound` | `token_coefficients`, `feature_gap`, `log_partition_derivative`, `projection_gap` |

The §2.3 objective uses the unconditioned probability of a strict correctly ordered correct/incorrect pair. The benchmark AUROC conditions on that pair and awards half credit to ties.
