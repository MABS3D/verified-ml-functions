# Revealing Epistemic Uncertainty in MLLMs via Causal-Invariant Masking

[Versioned source](https://arxiv.org/abs/2610.02887v1) · [Equation anchors](https://arxiv.org/html/2610.02887v1)

[Lean Masking](Lean/Masking.lean) · [PyTorch](pytorch/masking.py) · [Tests](tests/test_masking.py)

The catalog pins the attached PDF checksum. The 34 displayed groups below use the versioned HTML anchors, including unnumbered displays and appendices.

## Equations

| Source anchors | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| S3.Ex1, S3.E1 | Semantic grouping and direction of KL | `semanticLaw`, `semanticDivergence`, `extendedSemanticDivergence`, `klExtended_missing_support`, `kl_ratio` | `semantic_law`, `semantic_divergence`, `union_roi` |
| S3.E2, A1.Ex2–5, A1.E9–11 | Cancellation and partition-function change | `energyLaw`, `energyPartition`, `causal_cancellation`, `energy_partition_factor` | `energy_diagnostics` |
| S3.E3, A1.Ex6–8, A1.E12–16 | Exact Jensen gap, variance and remainder | `exponentialMoment`, `cumulant`, `tiltedLaw`, `exact_jensen_gap`, `varianceApproximation`, `tiltedThirdCumulant`, `taylorCumulant`, `semantic_taylor_bound` | `energy_diagnostics` |
| S3.E4–6 | Token expectation, cosine drift and sequence average | `expectedEmbedding`, `cosineDrift`, `expectedEmbeddingDrift` | `expected_embedding`, `embedding_drift` |
| S3.E7–8, A1.Ex9–14, A1.E17–20 | Directional law and affine vMF relation | `vmfDensity`, `vmfNormalizer`, `vmfMeanLength`, `vmfKL`, `sphericalMeanDrift`, `vmf_affine_drift` | `vmf_constants`, `vmf_kl`, `embedding_drift` |

## Implementation details

The kernels use a supplied grounding box set or a center crop and common semantic cluster labels. A positive masked cluster with zero original mass has infinite divergence. The energy law assumes the causal contribution is fixed under the transform.

## Inline formulas and appendix calculations

| Source | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| §§3.1–3.2 | Autoregressive product, mean token log likelihood, perplexity and semantic entropy | `sequenceProbability`, `meanTokenLogLikelihood`, `sequencePerplexity`, `semanticEntropy`, `isCausallyInvariant` | `sequence_statistics`, `semantic_entropy`, `semantic_divergence` |
| Appendix A.2 | Cumulant at zero, tilted moments and explicit cubic remainder bound | `cumulant_at_zero`, `cumulant_hasDerivAt`, `secondCumulantDerivative`, `tilted_third_bound`, `semantic_taylor_bound` | `cumulant_statistics`, `energy_diagnostics` |
| Appendices A.3–A.4 | Directional density, vMF expected vector, KL and affine drift | `vmfDensity`, `vmfExpectedVector`, `vmf_kl_from_unit_direction`, `vmf_affine_drift` | `vmf_log_density`, `vmf_constants`, `vmf_kl`, `spherical_mean_drift` |
| §§3.4 and 4 and Appendix B | Decoding budget, entailment pairs, mixed score and adaptive resolution | `decodingBudget`, `entailmentPairCount`, `mixedScore`, `resolutionBudget` | `semantic_law`, `mixed_score`, `adaptive_resolution` |

The finite cumulant bound assumes a normalized tilted law and an energy shift bounded in absolute value. The Taylor identity supplies the intermediate point for the remainder. The tensor perplexity uses only valid tokens and returns infinity when an observed token has zero probability.

Appendix A gives the exact log-moment formula and a Taylor argument. The Lean remainder bound takes the cumulant Taylor identity and bound on the third derivative as premises. PyTorch evaluates the exact gap and the quadratic term directly. The vMF constants are computed by polar-angle quadrature.

Appendix B mixes the scores with weight 0.05. Appendix C includes `squaredDistance`, `jensenShannon`, `harmonicMetric` and the forward and reverse KL scores.
