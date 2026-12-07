# NorMuon

Scaling an optimizer update. [Paper on arXiv, version 1](https://arxiv.org/abs/2510.05491v1).

## What Lean proves

Lean proves an RMS identity for a nonzero update and nonnegativity of the row statistic under its assumptions.

See [`rms_update`](Lean/NorMuon.lean#L14), [`second_nonneg`](Lean/NorMuon.lean#L18).

## What the tests check

Tests apply the same iterative polynomial to singular values and compare it with the matrix calculation. They also check the update scale and a zero gradient.

Open the [reference implementation](pytorch/normuon.py) or the test [`test_against_svd_polynomial`](tests/test_normuon.py#L4).

## Scope

These checks say nothing about which learning rate gives the best training run.

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.NorMuon.Proofs
python -m pytest -q Papers/NorMuon/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
