# Trust or Abstain? A Self-Aware RAG Approach

Xi Zhu et al. [arXiv:2605.18792v1](https://arxiv.org/abs/2605.18792v1)

[Lean declarations](Lean/SABER.lean) · [Shared evaluation](../Shared/Lean/SelectiveMetrics.lean) · [PyTorch kernels](pytorch/saber.py) · [Tests](tests/test_saber.py)

SABER estimates the reliability of the parametric-knowledge candidate (PK) and the contextual-knowledge candidate (CK). Each probe receives the prior and both sides' pooled reasoning features.

## Numbered equations

| Paper | Lean declaration and meaning |
| --- | --- |
| (1) | `sourceAnswers` invokes the frozen generator on PK and CK prompts. |
| (2) | `sourceLabels` compares both answers with the gold reference and returns two correctness bits. |
| (3) | `selfPrior` reads the prior representation at the chosen layer. |
| (4) | `traceState` takes a mean over reasoning-span states for an individual trace. |
| (5) | `pooledConditional` takes an equal-weight mean of the per-trace vectors on one side. |
| (6) | `jointFeature` concatenates the same prior with each side's conditional representation. |
| (7) | `pairedFeatures` and `reliabilityBeliefs` give the shared input and side-specific reliability predictors. |
| (8) | `accuracy` averages correctness over the evaluation set. |
| (9) | `contextFaithfulness` conditions accuracy on CK alone being correct. |
| (10) | `knowledgeFaithfulness` conditions accuracy on PK alone being correct. |
| (11) | `macroFaithfulness` averages the two conditional accuracies with equal weight. |
| (12) | `utility` assigns +1, −1 and 0 to a correct answer, wrong answer and abstention. |
| (13) | `selectiveScore` averages utility and `selectiveScore_eq_count` proves the equivalent count formula. |
| (14) | `selectiveCoverage` gives the fraction of cases with an answer. |
| (15) | `riskOnAnswered` gives the error fraction among answered cases. |
| (16) | `abstentionF1` compares the abstention set with `goldAbstentions`, the C00 cell. |

## Unnumbered formulas and protocols

| Paper | Lean declaration and meaning |
| --- | --- |
| §2 and Appendix B.2 | `cellItems` and `cellFrequency` define the four ground-truth groups and their proportions. `aliasMatch` states exact and contiguous-token matching after normalization. |
| §3.3 and §4.2 | `predictedCell`, `strongerSide`, `route` and `routedAnswer` implement both routing modes. `route_accepts_iff` and `route_coverage_monotone` characterize acceptance and its threshold dependence. `reportedThreshold` is the default experimental cutoff. |
| Appendices A.1–A.2 | `SelectiveQA.standardize`, `affine`, `relu`, `probeLogit`, `SelectiveQA.binaryLogitLoss` and `independentProbeLoss` give the normalized inference network and the two training losses. `reportedTraces` records the trace count. |
| Appendix A.3 | `SelectiveQA.outcome_count_partition` proves that the three selective outcome counts sum to the evaluation size. |
| Appendix E.2 and E.4 | `thresholdGrid` gives the sweep. `bestBaselineByMFS` retains the paired accuracy of the baseline with highest MFS, and `percentagePointChange` reports the paired differences. |

The PyTorch probes use independent 256–128 ReLU networks with dropout and fit per-coordinate normalization on the training features. The alias matcher uses NFKC, case folding, punctuation removal and token boundaries. The paper leaves equal-belief routing unspecified. The PyTorch default prefers PK, with a parameter to prefer CK. Lean accepts the tie choice explicitly.
