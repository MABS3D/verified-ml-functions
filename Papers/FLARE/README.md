# Quantifying Epistemic Uncertainty in Diffusion Models

[Versioned source](https://arxiv.org/abs/2602.09170v1) · [Equation anchors](https://arxiv.org/html/2602.09170v1)

[Lean FLARE](Lean/FLARE.lean) · [PyTorch](pytorch/flare.py) · [Tests](tests/test_flare.py)

The catalog pins the attached PDF checksum. The 77 displayed groups below use the versioned HTML anchors, including unnumbered displays and appendices.

## Equations

| Source anchors | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| S1.E1–6, S1.Ex1 | Forward Gaussian and reverse moments | `forwardMean`, `forwardVariance`, `cumulativeAlpha`, `gaussianForward`, `reverseMean`, `reverseStep`, `totalCovariance`, `identityCov` | `diffusion_schedule`, `forward_step`, `reverse_step`, `total_covariance` |
| S3.E7–12, S3.Ex2–3 | Parameter covariance, restricted Jacobian and trajectory weights | `crossCovariance`, `denoiserTaylor`, `localEpistemic`, `propagate`, `propagatedSum`, `selectColumns`, `ridgePrecision`, `inversePrecision` | `cross_covariance`, `denoiser_jacobian`, `ridge_solve_covariance`, `propagated_covariance` |
| S3.E13–14, S3.Ex4–5 | Empirical precision and solved trace | `gaussNewton`, `traceSolve`, `solves`, `trace_solve`, `localEpistemic` | `fisher_gauss_newton`, `fisher_trace_scores`, `flare_score` |
| S4.E15–18, S4.Ex6–9 | Fixed-noise, conditional and cross-covariance propagation | `localTotal`, `localEpistemic`, `crossCovariance`, `printedSectionFourStep`, `exactPropagation`, `scalar_variance_step` | `ridge_solve_covariance`, `exact_propagation`, `compare_cross_term` |
| S4.E19–22, S4.Ex10–11 | Least squares, Moore–Penrose covariance and subspace rate | `pushCovariance`, `solvesMinimumNorm`, `least_squares_trace`, `subspaceRate`, `traceGap` | `minimum_norm_covariance`, `ridge_solve_covariance`, `subspace_relative_rate`, `squared_norm_gap_bound` |
| S5.Ex12 | Filtering improvement | `gapClosure` | `gap_closure` |
| A1.E23–27, A1.Ex13–20 | MAP, Taylor law and conditional trace | `reverseStep`, `reverseNoiseVariance`, `posteriorMode`, `denoiserTaylor`, `conditional_constant_covariance`, `crossCovariance`, `localTotal`, `reportedCoefficients` | `fixed_noise_trajectory`, `diffusion_schedule`, `denoiser_jacobian`, `total_covariance`, `ridge_solve_covariance` |
| A2.Ex21–28 | Least-squares sketch and trace comparison | `leastSquaresLoss`, `solvesMinimumNorm`, `least_squares_trace`, `subspaceRate`, `squared_norm_gap` | `minimum_norm_covariance`, `subspace_relative_rate`, `squared_norm_gap_bound` |
| A5.Ex29, A6.Ex30 | Spectral decomposition and one-step case | `spectralInnovation`, `localEpistemic` | `spectral_innovation`, `ridge_solve_covariance` |
| A7.E28–34, A7.Ex31–37 | Covariance sign, directional bounds and linearization | `reverseMean`, `scalar_variance_step`, `crossCovariance`, `directionalBounds`, `schwartzBound`, `youngBound`, `denoiserTaylor`, `lipschitzCrossBound` | `reverse_step`, `exact_propagation`, `cross_covariance`, `directional_bounds`, `lipschitz_cross_bound`, `denoiser_jacobian` |
| A7.E35–37, A7.Ex38–40 | Measured cross-term recurrence and inference statistic | `sampleCross`, `exactPropagation`, `propagate`, `relativeCrossEffect`, `noninferiorityHypotheses` | `cross_covariance`, `compare_cross_term` |

## Implementation details

The covariance recurrence in §4 prints a positive cross term. Appendix G and the reverse update give the negative term. The Lean file records the printed expression and proves the scalar variance identity. The PyTorch recurrence uses the negative symmetrized matrix term, checked against sample covariance.

The relative Frobenius estimate in Appendix B gives a finite bound with factor two plus the relative error. The displayed rate remains valid to leading order. A nonzero sampling error, a linearization remainder, and the conditions in the subspace guarantee are explicit inputs.

Appendix C includes `bimodalSignal`, `chirpSignal` and `dampedSignal`. The numerical functions accept fixed noise and coefficients, so a toy denoiser suffices for the tests.
