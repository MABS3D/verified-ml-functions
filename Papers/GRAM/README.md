# Generative Recursive Reasoning

Baek et al., [arXiv:2605.19376v5](https://arxiv.org/abs/2605.19376v5), 30 October 2026. GRAM uses a shared recurrent core and random Gaussian residuals to explore multiple latent trajectories. [Authors' implementation](https://github.com/ahn-ml/gram-release).

## Equations and algorithms

| Source | Lean |
| --- | --- |
| (1), token and patch embedding | [Architecture](Lean/Architecture.lean), `encodeTokens` and `projectPatches` |
| (2), (3), conditional transition and segmentation | [Probability](Lean/Probability.lean), `stateTransition_apply`. [Dynamics](Lean/Dynamics.lean), `segments_eq_run` |
| (4)–(9), noise law, low-level refinement and high-level residual | [Gaussian](Lean/Gaussian.lean), `gaussianKernel_apply` and `reparam_law`. [Dynamics](Lean/Dynamics.lean), `proposal`, `transition_low` and `transition_high_zero` |
| (10)–(13), likelihood, ELBO and conditional KL chain rule | [Probability](Lean/Probability.lean), `evidence`, `elbo_le_log_evidence`, `pathLaw` and `fullElbo_eq_transition_expectations` |
| (14), surrogate and truncated gradients | [Training](Lean/Training.lean), `expectedSurrogate`, `truncatedSegment` and `frozen_prefix_derivative` |
| (15), two-head ACT | [Training](Lean/Training.lean), `actLoss`, `continueTarget`, `haltDouble` and `runUntil` |
| (16), LPRM | [Training](Lean/Training.lean), `lprmLoss`. [Dynamics](Lean/Dynamics.lean), `bestOf` |
| Algorithms 1 and 2, training and parallel inference | [Training](Lean/Training.lean), `trainSegments`, `haltBCE` and `adamW`. [Probability](Lean/Probability.lean), `independentPaths`. [Dynamics](Lean/Dynamics.lean), `candidates` and `majority_spec` |

[GaussianMoments](Lean/GaussianMoments.lean) proves the scalar KL formula and the expected log-ratio formula for a diagonal product. [Evaluation](Lean/Evaluation.lean) defines puzzle constraints, coverage, ARC transformations and the experimental metrics. The real-valued ELBO theorems state their absolute continuity, positivity and integrability hypotheses. The PSD square roots required by FID in Lean are explicit hypotheses.

The [PyTorch model](pytorch/model.py) supports the diagonal pre-projection Gaussian used by the authors. Lean also represents the paper's isotropic case. The PyTorch training surrogate averages the token losses, and its Monte Carlo ELBO sums the log likelihood and the per-transition KL. For vote ties, PyTorch selects the earliest candidate with maximum frequency. The [checks](tests/test_gram.py) use synthetic inputs and random model weights.

From the repository root, run the focused build, tests and demo.

```sh
lake --wfail build +Papers.GRAM.Proofs
python -m pytest -q Papers/GRAM/tests
python -m Papers.GRAM.pytorch
```
