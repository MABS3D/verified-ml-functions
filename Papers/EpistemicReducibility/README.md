# Epistemic Uncertainty Is Not the Reducible Kind

[Versioned source](https://arxiv.org/abs/2606.12646v1) · [Equation anchors](https://arxiv.org/html/2606.12646v1)

[Lean Reducibility](Lean/Reducibility.lean) · [PyTorch](pytorch/reducibility.py) · [Tests](tests/test_reducibility.py)

The catalog pins the attached PDF checksum. The 11 displayed groups below use the versioned HTML anchors, including unnumbered displays and appendices.

## Equations

| Source anchors | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| S3.E1–2 | Expected information decomposition and acquisition infimum | `expected_decomposition`, `mutualInformation`, `irreducible`, `posterior`, `unidentifiable_posterior`, `twoRegionFloor` | `two_region_floor`, `epistemic_after_probes`, `epistemic_with_overlap` |
| S4.E3–4 | Affinity, probe bounds and overlap exchange rate | `probeBounds`, `affinity_squared`, `binomialWeight`, `probeAverage`, `overlapBounds` | `probe_bounds`, `overlap_bounds`, `epistemic_after_probes`, `epistemic_with_overlap` |
| S5.E5–6 | Value identity and sign under unidentifiability | `conditionalInformation`, `informationGain`, `observation_value`, `in_support_gain_nonpositive` | `observation_value` |
| S5.E7–9, A1.E10–11 | Screened covariance, inverse, conditional slope and variance | `screenedCovariance`, `schurComplement`, `schurSlope`, `schurVariance`, `schurBlockInverse`, `different_amplitude_variance` | `gaussian_probe`, `explicit_block_inverse`, `squared_exponential` |

## Implementation details

The two-region code integrates the exact binomial sufficient statistic, including zero overlap. The finite observation identity holds by rearranging conditional entropies; the XOR test shows an observation can increase epistemic uncertainty.

The Gaussian calculation takes an in-support context covariance and cross-covariances. The positive-noise variance result and inflation factor are checked in Lean. Appendix A’s strictness for a particular kernel also uses the paper’s nonvanishing screened-covariance premise.

## Inline formulas and appendix calculations

| Source | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| §§3–4 | Predictive-problem tuple, finite context likelihood and noiseless information | `PredictiveProblem`, `contextLikelihood`, `twoRegionProblem`, `in_support_two_region_posterior`, `noiseless_query_information` | `two_region_posterior`, `two_region_floor`, `epistemic_after_probes` |
| §4 and Appendix B | Product-law affinity, binomial generating function, and finite-budget floor | `bhattacharyya_product`, `two_region_affinity`, `binomial_generating`, `finite_budget_floor` | `probe_bounds`, `overlap_bounds`, `epistemic_with_overlap` |
| Appendices A and C | Amplitude kernel, screened conditional coefficients and evidence-weighted Gaussian components | `amplitudeKernel`, `conditionalProbeCoefficients`, `conditionalProbeMean`, `gaussianLogEvidence`, `posterior` | `amplitude_kernel`, `gaussian_probe`, `gp_mixture_posterior`, `gaussian_mixture_information` |

The Gaussian information integral uses configurable one-dimensional Gauss–Hermite quadrature. The finite-budget floor theorem takes the paper's lower bound as a premise and proves the Bernoulli-inequality step.

§§6–8 include `limitingWeight`, `projectedVariance`, `inflation_factor`, `hoeffdingRadius` and `false_rejection_requires_error`. Appendices B and C give the binomial averaging and simulation settings.
