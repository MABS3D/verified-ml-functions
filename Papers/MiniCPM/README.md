# MiniCPM / WSD

A warmup, stable and decay schedule. [Paper on arXiv, version 3](https://arxiv.org/abs/2404.06395v3).

## What Lean proves

Lean proves the value on the stable part of the schedule and a relation for equal scaling exponents.

See [`plateau`](Lean/WSD.lean#L6), [`equal_exponents`](Lean/WSD.lean#L11).

## What the tests check

Tests check the boundaries and the allocation of model size and tokens under a fixed compute budget.

Open the [reference implementation](pytorch/wsd.py) or the test [`test_boundaries_and_optimum`](tests/test_wsd.py#L3).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.MiniCPM.Proofs
python -m pytest -q Papers/MiniCPM/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
