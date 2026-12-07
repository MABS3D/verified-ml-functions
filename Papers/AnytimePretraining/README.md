# Anytime Pretraining

Averaging training iterates. [Paper on arXiv, version 2](https://arxiv.org/abs/2602.03702v2).

## What Lean proves

Lean proves the running-mean update. Further files study Gaussian regression and prediction risk under explicit spectral and window assumptions.

See [`mean_step`](Lean/Anytime.lean#L12), [`pair_transition`](Lean/AnytimeCovarianceUpdate.lean#L11).

## What the tests check

Tests compare the covariance recurrence with a matrix calculation and check averaging windows, cutoffs and risk on specified examples.

Open the [reference implementation](pytorch/anytime.py) or the test [`test_moment_and_average`](tests/test_anytime.py#L3).

## Scope

The theorem and its proof use different cutoffs in the cited version. The companion note explains where the printed bound fails. [Read the worked example.](https://github.com/MABS3D/ml-paper-counterexamples-lean/blob/main/docs/anytime-pretraining.md)

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.AnytimePretraining.Proofs
python -m pytest -q Papers/AnytimePretraining/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
