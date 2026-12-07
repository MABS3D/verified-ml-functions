# DeepCrossAttention

Mixing the inputs to attention. [Paper on arXiv, version 2](https://arxiv.org/abs/2502.06785v2).

## What Lean proves

Lean characterizes four linear function classes and derives Gaussian moments used in the risk calculation.

See [`baseClass_exact`](Lean/DCABaseClass.lean#L42), [`corrected_B6`](Lean/DCAMoment.lean#L108).

## What the tests check

Tests build the gate directly, check the three sets of projection weights and evaluate the Gaussian moment by quadrature.

Open the [reference implementation](pytorch/dca.py) or the test [`test_exact_moment_witness`](tests/test_dca.py#L25).

## Scope

We use the gate equation on page 4. Figure 3 gives a different order of operations. The fifth inclusion in Theorem 4.1 and the printed moment in B.6 have counterexamples under the readings documented in the companion note. [Read the worked example.](https://github.com/MABS3D/ml-paper-counterexamples-lean/blob/main/docs/deep-cross-attention.md)

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.DeepCrossAttention.Proofs
python -m pytest -q Papers/DeepCrossAttention/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
