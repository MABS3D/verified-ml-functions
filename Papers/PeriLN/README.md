# Peri-LN

Normalizing a residual branch. [Paper on arXiv, version 3](https://arxiv.org/abs/2502.02732v3).

## What Lean proves

Lean proves the variance identity for a sum, including the covariance term. A branch that contributes zero leaves the residual unchanged.

See [`variance_add`](Lean/PeriLN.lean#L10), [`zero_branch`](Lean/PeriLN.lean#L33).

## What the tests check

Tests compare the normalization Jacobian with automatic differentiation and run a residual block with a zero branch.

Open the [reference implementation](pytorch/periln.py) or the test [`test_jacobian_and_bound`](tests/test_periln.py#L4).

## Scope

Dropping the covariance term requires an additional assumption.

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.PeriLN.Proofs
python -m pytest -q Papers/PeriLN/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
