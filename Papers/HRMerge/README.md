# HR-Merge

Jiakang Huang et al., *HR-Merge: Model Merging with Headroom-Weighted Residual Refinement*. The coverage follows arXiv v1. The source hashes are in the repository catalog. [arXiv 2611.27377v1](https://arxiv.org/abs/2611.27377v1) · [HTML](https://arxiv.org/html/2611.27377v1) · [PDF](https://arxiv.org/pdf/2611.27377v1)

## Numbered formulas

[Core.lean](Lean/Core.lean) contains the algorithm and the validation guarantee. [Theory.lean](Lean/Theory.lean) contains the paired statistical bound and the fixed-coefficient second round.

| Equation | Lean definition or proof |
| --- | --- |
| (1) | `taskVector` subtracts the shared backbone from each expert. |
| (2) | `baseDirection` computes the shared update and `stageZero` applies the base scale. |
| (3) | `headroom` clips the relative validation deficit at zero. `headroom_bounds` gives its range. |
| (4) | `residual` subtracts the scaled base direction from the task vector. |
| (5) | `topMask` and `patchedModel` apply the coordinatewise residual mask. |
| (6) | `buildStage` composes `baseDirection` and `stageZero` in Algorithm 1. |
| (7) | `buildStage` computes each `headroom` with that task's expert and base validation scores. |
| (8) | `buildStage` uses `residual` for every task. |
| (9) | `temperature` multiplies the headroom standard deviation by the temperature constant. |
| (10) | `headroomWeights` applies the temperature softmax times the number of tasks. |
| (11) | `refinementDirection` re-merges the weighted residuals. |
| (12) | `strengthObjective` and `selectStrength_spec` specify the Algorithm 1 argmax. |
| (13) | `hrMerge` returns the base plus the selected refinement. |
| (14) | `temperature` supplies the dispersion-adaptive temperature in §5.2. |
| (15) | `headroomWeights_sum`, `headroomWeights_const` and `headroomWeights_mono` check normalization, the uniform case and allocation order. |
| (16) | `refinementDirection` applies the specified operator to the weighted residuals. |
| (17) | `normalizedAccuracy` and `selectStrength_spec` give the expert-normalized objective and its maximizer on the zero-augmented grid. |
| (18) | `candidateModel` and `hrMerge` give the deployed parameters. |
| (19) | `validation_fail_closed` and `hrMerge_validation` prove Proposition 1. |
| (20) | `empiricalDisagreement` averages prediction disagreement indicators. |
| (21) | `transfer_from_paired_bound`, `transfer_failure_mass` and `success_mass_at_least` derive the transfer guarantee from fixed-candidate tails. |
| (22) | `transferSlack` is the explicit bound with n − 1 in both denominators. |
| (23) | `candidateSet` gives the Cartesian product. `candidateSet_card` and `reportedCandidateCount_eq` verify its size formula and the 18,900 count. |
| (24) | `pairedDifference` is the difference of the two correctness indicators. `pairedDifference_values` verifies its range. |
| (25) | `expectedSquaredDifference_le` proves the population inequality. `empiricalVariance_le_disagreement` proves its sample-variance counterpart. |
| (26) | `bernstein_lower_from_unit`, `bernsteinFailure` and `finite_failure_mass` derive the signed penalty from the unit-interval form and lift the fixed-candidate tails to the family. |
| (27) | `secondResidual_eq` rewrites the residual after round one. |
| (28) | `roundTwoDirection_eq` proves the second direction is a scalar multiple under fixed coefficients and weights. |
| (29) | `roundTwoModel_eq` proves the effective-strength identity. `oneRound_returns_zero` proves Proposition 2 with the grid reachability hypothesis and zero-first ties. |

## Unnumbered formulas and appendix protocols

| Location | Lean definitions and proofs |
| --- | --- |
| §4 and Appendix A | `topCoordinates`, `topPercentageCount` and `patchInterference` give the magnitude ranking, percentage budgets and source-by-target accuracy changes. |
| Appendix B.1 | `testNormalizedAccuracy` uses the expert test denominators and reports a percentage. `normalizedAccuracy` supplies the distinct validation objective. |
| Appendix B.2 | `arithmeticScaleGrid`, `temperatureGrid`, `coarseStrengthGrid`, `fineStrengthGrid`, `chooseTemperature`, `calibrateFirstNonflat` and `selectStrengthWithMargin` specify the grids, calibration and deployment margin. |
| Appendices B.2–D | `mapStageDirection`, `loraUpdate`, `isotropicFromSVD`, and the LoRA and retest grids in [Diagnostics.lean](Lean/Diagnostics.lean) capture the LoRA refinement variants. |
| Appendices E–G | `taskDeltas` and `taskWinLossCounts` summarize paired accuracy changes. The test denominators are supplied from the chosen split. |
| Appendices H–I | `earlyStopPrefix` and `selectEarlyStrength_no_worse` handle early stopping. `reportedTaskPasses`, `calibrationEvaluations_eq`, `totalMergeCost`, `refinementEvaluationCost` and `incrementalParameterBuffer` express the accounting. |
| Appendix J | `winsOnly`, `lossesOnly`, `correctnessDiscordance`, `pairedAccuracyGain`, `discordantWinFraction` and `exactTwoSidedBinomial` give the paired counts and exact McNemar statistic. `taskStratifiedGain` and `stratifiedInterval` give the equal-task paired summary. |
| Appendix K | `permutedWeights`, `movesMostWeighted`, `temperature_permuted`, `summedResidualDirection`, `singleStageDirection`, `summedVariantGrid`, `singleStageGrid`, `baseRetuneGrid` and `validationFractions` specify the controls. |
| Appendix L | `populationStd`, `worstTask`, `bottomQuartile`, `recoverability`, `recoveryToDamage`, `spearman` and `spearmanPermutationP` give the imbalance and recoverability diagnostics. |
| Appendix M | `expectedAccuracy_sub`, `pairedDifference_unit`, `confidenceLog`, `taskConfidenceLog` and `normalizedTransfer_from_task_bounds` check the gain identity, bounded rescaling, logarithms and the expert-normalized multi-task aggregation. |

Lean uses the cited empirical Bernstein inequality as a fixed-candidate tail hypothesis after conditioning on the construction split. The union bound, second-moment and variance comparisons, substitution of the explicit slack and normalized task aggregation are proved in Lean. Appendix M's transfer guarantee requires the independent construction split. [Maurer and Pontil](https://arxiv.org/abs/0907.3740)

The headroom scale uses population standard deviation. It gives the reported QNLI weight of about 3.07 when computed from the six headrooms rounded in Table 7. A zero-temperature vector gets uniform weights. The strength selector tries zero first, keeps the earliest candidate on a tie, and uses a strict threshold when a validation margin is requested. The paper's 0.05 normalized points correspond to a margin of 0.0005 in the ratio returned by `normalizedAccuracy`.

The coordinate budget rounds down, with coordinate order breaking magnitude ties. Test aggregation uses supplied expert test scores. The task-stratified interval uses the within-task paired sample variance with a supplied normal critical value. Spearman uses average ranks for ties. The permutation statistic accepts an enumeration of permutations. The LoRA isotropization uses the mean retained singular value. [Iso-C](https://arxiv.org/abs/2502.04959)

## PyTorch

[merge.py](pytorch/merge.py) applies Algorithm 1 to stacked task vectors. Pass the merger for the chosen parameter space and the base scale selected by its own protocol. The same operator is used in both stages by default. A separate refinement operator and an optional direction transform implement the variants in Appendices B and F. The validation function supplies one accuracy per task. The construction callback can supply headroom scores from a distinct split.

```python
import torch

from Papers.HRMerge.pytorch.merge import hr_merge, task_arithmetic

backbone = torch.zeros(2, dtype=torch.float64)
deltas = torch.tensor([[2., 0.], [0., 2.]], dtype=backbone.dtype)

def validate(model):
    displacement = model[0] - 1
    return torch.stack((.4 + .25 * displacement, .9 - .05 * displacement))

result = hr_merge(backbone, deltas, task_arithmetic, base_scale=.5,
                  validate=validate, expert_validation=[1., 1.])
```

[diagnostics.py](pytorch/diagnostics.py) provides the paired scores, transfer slack, exact tests and task summaries. The numerical tests use synthetic tensors and the rounded headroom inputs from Table 7.

```sh
lake --wfail build +Papers.HRMerge.Proofs
python -m pytest -q Papers/HRMerge/tests
```
