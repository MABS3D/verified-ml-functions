# Latent Thoughts Tuning

Mixing a predicted embedding with context. [Paper on arXiv, version 2](https://arxiv.org/abs/2602.10229v2).

## What Lean proves

Lean proves a squared-error decomposition, a contraction identity and an optimal mixing coefficient under its denominator condition.

See [`minimizer`](Lean/LTTuning.lean#L8), [`contraction`](Lean/LTTuning.lean#L14).

## What the tests check

Tests check the constrained coefficient, distances to a segment and the feedback path through a small causal model.

Open the [reference implementation](pytorch/lttuning.py) or the test [`test_optimal_and_exclusion`](tests/test_lttuning.py#L3).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.LatentThoughtsTuning.Proofs
python -m pytest -q Papers/LatentThoughtsTuning/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
