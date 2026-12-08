# A Mechanistic Analysis of Looped Reasoning Language Models

Hugh Blayney et al., NeurIPS 2026. The equations and proposition numbering follow the supplied OpenReview PDF with SHA-256 `ce4e95b6553d928a6e8b7aff66b05ae2e2ce425e01d4c08c7482ae72f16dc9a7`. [OpenReview PDF](https://openreview.net/pdf?id=IZqME3ZTLU) · [arXiv bibliographic reference](https://arxiv.org/abs/2604.11791v2).

## Equation-by-equation coverage

| Equation | Definition or proof in [MechanisticLoops.lean](Lean/MechanisticLoops.lean) |
| --- | --- |
| (1) | `projectedScores`, `projectedScores_sandwich` and `projectedAttention` express the query, key and value projections and row-wise softmax. |
| (2) | `block` implements both residual updates and the four optional normalization slots. |
| (3) | `mixing` sums causal row entropies after the first row, with the normalization for each row. `mixing_mem` proves the range `[0, 1]` on normalized causal rows. |
| (4) | `matrixDynamics` adds the state map, input map and residual. |
| (5) | The premise of `rotated_fixed` is the fixed-point equality at the current phase. |
| (6) | `shiftIndex_succ` advances the layer index and `rotated_apply` evaluates the shifted composition. |
| (7) | `shiftIndex_wrap` wraps the last layer index to the first in `rotated_apply`. |
| (8) | The `congrArg` step in `rotated_fixed` applies the moved prefix to both sides of (5). |
| (9) | `rotated_fixed` concludes the fixed-point equality at the new phase. `cycle_rotation_fixed` covers arbitrary cyclic rotations. |
| (10) | `softmax_step_bound` applies the Lipschitz hypothesis at the two matrices of projected logits. |
| (11) | `projectedScores_sub` expands the difference of the logits and `projectedScores_bound` bounds its Frobenius norm. |
| (12) | `projectedAttention_bound` combines (10) and (11) for the attention patterns. |
| (13) | `sinkScore` averages the attention mass in a given column. |
| (14) | `sinkRate` counts the fraction of heads at or above the threshold. |
| (15) | `meanRowEntropy` averages the unnormalized row entropies. |
| (16) | `columnConcentration` and `columnConcentration_eq` give both forms of the concentration. `sinkScore_sum` normalizes the column masses and `columnConcentration_mem` proves the range `[0, 1]`. |

Section 2.1's unnumbered recurrence formulas use `injectInput`, `injectInput_split`, `cycle` and `run`. Table 1's normalization placements use `block` and `ouroBlock`. In (1), the value projection sets the head's output width.

Proposition 3.1 assumes a fixed point of the complete cycle. Proposition 3.2 takes the row-softmax Lipschitz constant as a hypothesis. Proposition 3.3 takes the circular-law spectral estimate as an external premise. `matrixSpectralRadius` uses the complex spectrum of the state map, `gaussian_edge_lt_one` checks the scale inequality, and `stable_edge_ae` proves almost-sure eventual linear stability from an almost-sure limiting radius strictly below one.

Appendix D's `classifyTrajectory` includes the least-squares fit, detrending, Hann window, non-DC Fourier peak, amplitude correction and the four classification branches. `leastSquares_trend` proves optimality of the fit and `dominantNonDCBin_spec` verifies the selected spectral maximum. The real-valued Fourier specification uses direct sums.

The per-token similarity and Appendix C scoring formulas are available as `phaseCosine`, `linearProbe`, `logitLens`, `optionLogScore` and `optionAccuracy`.

## PyTorch

The [PyTorch reference](pytorch/loops.py) supports causal and unmasked attention, repeated states with optional input injection, per-phase cosine similarities, mixing and sink diagnostics, spectral radii, linear probes and logit-lens option scoring. It computes the classifier with `torch.fft.rfft`. The [tests](tests/test_mechanistic_loops.py) cover rectangular projections, a two-phase cycle, uniform causal attention, orbit and slider examples, and multiple-choice scoring. Checkpoint and benchmark results are reported measurements from the paper.

Run these commands from the repository root.

```sh
lake --wfail build +Papers.MechanisticLoops.Proofs
python -m pytest -q Papers/MechanisticLoops/tests
```
