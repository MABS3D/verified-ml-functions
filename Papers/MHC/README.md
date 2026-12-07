# Manifold-Constrained Hyper-Connections

Normalizing a stream-mixing matrix. [Paper on arXiv, version 2](https://arxiv.org/abs/2512.24880v2).

## What Lean proves

Lean proves that multiplying two doubly stochastic matrices preserves that property.

See [`composite`](Lean/MHC.lean#L11), [`nonexpansive`](Lean/MHC.lean#L14).

## What the tests check

Tests check an explicit sequence of column and row normalizations and differentiate through the mixing step.

Open the [reference implementation](pytorch/mhc.py) or the test [`test_column_then_row`](tests/test_mhc.py#L4).

## Scope

A finite number of Sinkhorn iterations gives an approximation.

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.MHC.Proofs
python -m pytest -q Papers/MHC/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
