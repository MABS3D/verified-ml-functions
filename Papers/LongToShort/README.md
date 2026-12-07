# Long-to-Short

Merging weights using curvature. [Paper on arXiv, version 1](https://arxiv.org/abs/2611.03834v1).

## What Lean proves

Lean evaluates a two-dimensional trace estimator and the shift in the mean merging coefficient.

See [`mean_shift`](Lean/LongShort.lean#L7), [`hutchinson_two`](Lean/LongShort.lean#L8).

## What the tests check

Tests enumerate all sign vectors in a small case, compare their mean with the exact trace and merge weights in small differentiable models.

Open the [reference implementation](pytorch/longshort.py) or the test [`test_hessian_diagonal_and_shift`](tests/test_longshort.py#L3).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.LongToShort.Proofs
python -m pytest -q Papers/LongToShort/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
