# Strong yet Controllable LLM Abstention without Learning to Abstain

Junwei Zhang et al. [arXiv:2610.16318v2](https://arxiv.org/abs/2610.16318v2)

[Lean declarations](Lean/TAPS.lean) · [Shared evaluation](../Shared/Lean/SelectiveMetrics.lean) · [PyTorch kernels](pytorch/taps.py) · [Tests](tests/test_taps.py)

TAPS combines an accuracy-trained answer generator with post-hoc confidence selection. The evaluation fixes a common set of valid questions so that native and post-hoc policies can be compared at the same answer count.

## Numbered equations

| Paper | Lean declaration and meaning |
| --- | --- |
| (1) | `answeredCoverage` and `answeredRisk` give the accepted fraction and conditional error rate. |
| (2) | `riskCoverageIntegral` integrates the risk–coverage curve on the unit interval. |
| (3) | `error_transition_decomposition` proves the finite-sample error count identity from `transitionCount`. |
| (4) | `baselineRisk`, `answeringGain` and `distinguishingGain` give the terms in `decomposedRisk`. `observed_risk_decomposition` proves the resulting risk formula when both groups are nonempty. |
| (5) | `accuracyReward` gives +1 for a valid correct answer and −1 otherwise. |
| (6) | `postHocAnswer` accepts the candidate when its confidence meets the threshold. |
| (7) | `truthRLReward` assigns the ternary reward with a configurable abstention payoff. |
| (8) | `vanillaConfidence` averages the conditional log probabilities over final-answer tokens. |
| (9) | `labelLogLikelihood` sums the log probabilities of each label sequence and `pTrue` normalizes their masses. |
| (10) | `clusterProbability`, `semanticEntropy` and `semanticConfidence` give valid-sample frequencies, entropy and its negative. |
| (11) | `nativeMetrics` gives the native accepted count, coverage and risk. |
| (12) | `prefixCoverage`, `prefixRisk` and `empiricalAURC` give the right-endpoint empirical curve and its area. |
| (13) | `answerAccuracy` is overall candidate accuracy before rejection. |
| (14) | `distinguishingAUROCOn` forms the correct and incorrect sets and `distinguishingAUROC` scores ties as one half. |

## Unnumbered formulas and protocols

| Paper | Lean declaration and meaning |
| --- | --- |
| §§3–4.1 and Fig. 2 | `SelectiveQA.answered` is the native answer set. `errorsBefore`, `errorsAfter` and `transitionCount` give the before/after counts underlying the risk decomposition. |
| Appendix B and C.2 | `rewardSweep` and `mainTruthRewards` record the two abstention-reward grids. `ucpoGroupAdvantages` applies the paper's zero-advantage rule when a rollout group lacks a correct or a wrong response. |
| Appendix C.3 | `SelectiveQA.standardize`, `correctnessProbe`, `probeRegularizationGrid`, `probeLogLoss` and `ridgeProbeObjective` give the standardized logistic score, the search grid, validation log loss and the L2-penalized objective. |
| Appendix C.5 | `commonValid`, `SelectiveQA.rankByConfidence`, `matchedAnswers`, `matchedAnswers_length` and `riskAtMatchedCoverage` fix the evaluation population and the number surfaced. Lean takes a tie-order permutation as input. The PyTorch ranker samples it uniformly by default and accepts a supplied permutation for reproducibility. |
| Appendix D | `judgeAgreement`, `judgeFalseAcceptance`, `judgeFalseRejection` and `judgeWrongAbstentionSwap` are the judge audit statistics. |
| Appendix E–H | The decomposition and curve declarations apply to each evaluation group. `postHocNativeAnswers` and `postHoc_native_coverage_cap` model the partial curve obtained by further filtering a natively abstaining policy. Coverage still uses the total question count. |

The confidence kernels accept token log probabilities and masks, semantic cluster assignments or probe features. A caller supplies the outputs of the answering model, clustering procedure and correctness judge. The behavioral decomposition in PyTorch returns an undefined conditional ratio as `None` when the corresponding group is empty.
