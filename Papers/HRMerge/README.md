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
| (5) | `topMask` and `patchedModel` apply the coordinatewise residual mask. `fullResidualPatch_recovers` checks the endpoint with all coordinates retained. |
| (6) | `buildStage` composes `baseDirection` and `stageZero` in Algorithm 1. |
| (7) | `buildStage` computes each `headroom` with that task's expert and base validation scores. |
| (8) | `buildStage` uses `residual` for every task. |
| (9) | `temperature` multiplies the headroom standard deviation by the temperature constant. |
| (10) | `headroomWeights` applies the temperature softmax times the number of tasks. |
| (11) | `refinementDirection` re-merges the weighted residuals. |
| (12) | `strengthObjective` and `selectStrength_spec` specify the Algorithm 1 argmax. |
| (13) | `hrMerge` returns the base plus the selected refinement. |
| (14) | `temperature` supplies the dispersion-adaptive temperature in §5.2. |
| (15) | `headroomWeights_sum`, `headroomWeights_mean`, `headroomWeights_const` and `headroomWeights_mono` check normalization, the uniform case and allocation order. |
| (16) | `refinementDirection` applies the specified operator to the weighted residuals. |
| (17) | `normalizedAccuracy` and `selectStrength_spec` give the expert-normalized objective and its maximizer on the zero-augmented grid. |
| (18) | `candidateModel` and `hrMerge` give the deployed parameters. |
| (19) | `validation_fail_closed` and `hrMerge_validation` prove Proposition 1. |
| (20) | `empiricalDisagreement` averages prediction disagreement indicators. |
| (21) | `transfer_from_predictions` derives the guarantee for paired predictions selected by empirical accuracy. `success_mass_at_least` converts the failure bound to a lower bound on success. |
| (22) | `transferSlack` is the explicit bound with n − 1 in both denominators. |
| (23) | `candidateSet` gives the Cartesian product. `publishedCandidateGrid_card` counts the distinct strengths in the two published 30-point base-grid families. |
| (24) | `pairedDifference` is the difference of the two correctness indicators. `pairedDifference_values` verifies its range. |
| (25) | `expectedSquaredDifference_le` proves the population inequality. `empiricalVariance_le_disagreement` proves its sample-variance counterpart. |
| (26) | `complementVariance` checks the variance rescaling. `bernstein_lower_from_unit`, `bernsteinFailure` and `finite_failure_mass` derive the signed penalty and lift the fixed-candidate tails to the family. |
| (27) | `secondResidual_eq` rewrites the residual after round one. |
| (28) | `roundTwoDirection_eq` proves the second direction is a scalar multiple under fixed coefficients and weights. |
| (29) | `roundTwoModel_eq` proves the effective-strength identity. `oneRound_returns_zero` proves Proposition 2 with the grid reachability hypothesis and zero-first ties. |

## Unnumbered formulas and appendix protocols

| Location | Lean definitions and proofs |
| --- | --- |
| §4 and Appendix A | `topCoordinates`, `topPercentageCount` and `patchInterference` give the magnitude ranking, percentage budgets and source-by-target accuracy changes. `meanHeadroomGainCorrelation` averages the per-setting rank correlations. |
| Appendix B.1 | `taskAccuracyPercent` gives the per-task percentage and `testNormalizedAccuracy_mean` verifies its aggregation. `selectStrength_scale` proves that converting the validation objective to percentage points preserves the argmax. |
| Appendix B.2 | `arithmeticScaleGrid`, `temperatureGrid`, `coarseStrengthGrid`, `fineStrengthGrid`, `selectBaseScale_spec`, `chooseTemperature`, `calibrateFirstNonflat` and `selectStrengthWithMargin` specify the grids, calibration and deployment margin. `weightAveraging_eq` verifies the fixed scale 1/T for weight averaging. |
| Appendices B.2–D | `mapStageDirection`, `loraUpdate`, `isotropicFromSVD`, and the LoRA and retest grids in [Diagnostics.lean](Lean/Diagnostics.lean) capture the LoRA refinement variants. |
| Appendices E–G | `taskDeltas` and `taskWinLossCounts` summarize paired accuracy changes. `fixedMerge_reweighted` gives the effective task-vector coefficients for Appendix F's fixed-coefficient merge. |
| Appendices H–I | `earlyStopPrefix` and `selectEarlyStrength_no_worse` handle early stopping. `reportedTaskPasses`, `calibrationEvaluations_eq`, `mergeAndSelectionCost`, `fullFineTuneSelectionCost` and `incrementalParameterBuffer` express the accounting. |
| Appendix J | `winsOnly`, `lossesOnly`, `pooledPairedCounts`, `pairedAccuracyGain_eq`, `correctnessDiscordance_eq_moment` and `exactTwoSidedBinomial` give the paired counts, mean gain, discordance and exact McNemar statistic. `taskStratifiedGain`, `stratifiedInterval` and `stratifiedNormalPValue` give a paired summary with a normal approximation for the stratified inference. |
| Appendix K | `permutedWeights`, `movesMostWeighted`, `temperature_permuted`, `summedResidualDirection`, `singleStageDirection`, `summedVariantGrid`, `singleStageGrid`, `baseRetuneGrid` and `validationFractions` specify the controls. |
| Appendix L | `populationStd`, `worstTask`, `bottomQuartile`, `recoverability`, `recoveryToDamage`, `spearman` and `spearmanPermutationP` give the imbalance and recoverability diagnostics. |
| Appendix M.1 | `publishedCandidateGrid_card` verifies the count from the grids. `reportedSlack_tenfold_lt` proves the under-20% slack increase for the reported δ = 0.05. |
| Appendix M.3 | `expectedAccuracy_sub` and `empiricalAccuracy_sub` give the paired gain identities. `taskConfidenceLog_eq` gives the log factor at confidence δ/T. `multiTask_transfer_failure_mass` uses the normalized empirical mean and a joint union bound across tasks and candidates. |
| Appendix M.4 | `minimumTaskSampleSize`, `pooledPairedCounts` and `measuredSlackPoints` cover Table 16's sample sizes, pooled discordance counts and variance-based penalty in accuracy and expert-normalized points. `correctnessDiscordance_le_prediction` proves that the stored correctness disagreement is bounded by the prediction disagreement used in equation (20). |
| Appendix M.5 | `secondResidual_eq`, `fixedMerge_residual_direction`, `roundTwoDirection_eq` and `roundTwoModel_eq` verify the residual, common scalar shift and effective-strength formulas. |

Lean uses the cited empirical Bernstein inequality as a fixed-candidate tail hypothesis after conditioning on the construction split. The union bound, second-moment and variance comparisons, substitution of the explicit slack and normalized task aggregation are proved in Lean. Appendix M's transfer guarantee requires the independent construction split. Its reported 18,900-candidate calculation uses 30 base scales. Appendix B.2 fixes the weight-averaging scale at 1/T. [Maurer and Pontil](https://arxiv.org/abs/0907.3740)

The headroom scale uses population standard deviation. It gives the reported QNLI weight of about 3.07 when computed from the six headrooms rounded in Table 7. A zero-temperature vector gets uniform weights. The strength selector tries zero first, keeps the earliest candidate on a tie, and uses a strict threshold when a validation margin is requested. The paper's 0.05 normalized points correspond to a margin of 0.0005 in the ratio returned by `normalizedAccuracy`.

The coordinate budget rounds down, with coordinate order breaking magnitude ties. Test aggregation uses supplied expert test scores. The stratified interval uses the within-task paired sample variance with a supplied normal critical value. The corresponding stratified p-value uses the normal tail. Spearman uses average ranks for ties. The permutation statistic accepts an enumeration of permutations. The LoRA isotropization uses the mean retained singular value. [Iso-C](https://arxiv.org/abs/2502.04959)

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
