# A Bitter Lesson for Data Filtering

Comparing observed filtering runs. [Paper on arXiv, version 1](https://arxiv.org/abs/2605.19407v1).

## What Lean proves

Lean proves a basic bound for the best value on a finite list and gives the loss of a uniform baseline.

See [`best_le_first`](Lean/Filtering.lean#L6), [`random_baseline`](Lean/Filtering.lean#L11).

## What the tests check

Tests compare observed scores, check a weighted filtering gain and evaluate a rank-constrained fit against its population loss.

Open the [reference implementation](pytorch/filtering.py) or the test [`test_comparison`](tests/test_filtering.py#L3).

## Scope

The best measured run depends on the runs supplied. This exercise cannot establish which documents to keep in a new corpus.

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.DataFiltering.Proofs
python -m pytest -q Papers/DataFiltering/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
