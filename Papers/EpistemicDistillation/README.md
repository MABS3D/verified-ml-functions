# Efficient Epistemic Uncertainty Estimation for Large Language Models via Knowledge Distillation

[Versioned source](https://arxiv.org/abs/2602.01956v1) · [Equation anchors](https://arxiv.org/html/2602.01956v1)

[Lean Distillation](Lean/Distillation.lean) · [PyTorch](pytorch/distillation.py) · [Tests](tests/test_distillation.py)

The catalog pins the attached PDF checksum. The 22 displayed groups below use the versioned HTML anchors, including unnumbered displays and appendices.

## Equations

| Source anchors | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| S3.Ex1–3, A1.Ex16–18 | Posterior average and both forms of target epistemic uncertainty | `targetAverage`, `targetEU`, `targetEU_eq_kl`, `mutualInformation`, `mutual_eq_mean_kl` | `weighted_mixture`, `mutual_information` |
| S3.Ex4–8 | Target-to-draft KL upper bound and its expansion | `mean_kl_split`, `target_upper_bound`, `kl_ratio` | `target_bound` |
| S3.Ex9–13, S3.E1, A1.Ex19–21 | Uniform draft approximation; JSD plus directional bias | `posteriorProxyError`, `draftMixture`, `varianceProxy`, `biasProxy`, `bias_variance`, `mean_kl_split` | `bias_variance`, `group_drafts` |
| S3.Ex14–15 | Stochastic distillation objective and minimizing mixture | `osdObjective`, `mixture_minimizes_mean_kl` | `osd_loss`, `weighted_mixture` |

## Implementation details

The forward-KL proofs work for finite posterior samples. The mixture-minimizer result uses strictly positive normalized probabilities. The proxy-posterior assumption is separate from the exact bias–variance identity.

Appendix B uses `lowRankPerturbation`, `groupDrafts`, `logisticCalibration`, `rmse`, `rankFidelity`, `brier` and `calibrationError`. The paper leaves the sequence reduction unnamed; the PyTorch API exposes the mean and sum over observed tokens.

## Inline formulas and appendix calculations

| Source | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| §§3.2–3.3 | Draft mixture, estimated uncertainty and directional KL terms | `draftMixture`, `varianceProxy`, `biasProxy`, `bias_variance` | `bias_variance`, `weighted_mixture` |
| §§4–6 and Appendix B | Weighted inference costs, relative overhead and paired concordance | `inferenceCost`, `relativeInferenceCost`, `reported_lightweight_inference_cost`, `concordance` | `inference_cost`, `concordance` |
| Appendices B.6 and C.3 | Number of drafts and EU over the individual drafts trained on disjoint partitions | `draftBudget`, `partitionDraftLaw`, `partitionEU` | `partition_eu`, `group_drafts` |

The reported baseline is three passes of the eight-billion-parameter model. Six one-billion-parameter drafts plus one eight-billion-parameter proxy pass give 14 parameter-equivalent billions and a relative cost of 7/12.
