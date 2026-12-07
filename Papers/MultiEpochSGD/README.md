# Larger Datasets Can Be Repeated More

Reusing examples across SGD epochs. [Paper on arXiv, version 2](https://arxiv.org/abs/2511.13421v2).

## What Lean proves

Lean expresses updates as ordered affine maps. The additional files analyze risk and matrix products for specified regression models and schedules.

See [`affine_update`](Lean/MultiEpoch.lean#L6), [`one_pass`](Lean/MultiEpoch.lean#L8).

## What the tests check

Tests compare reshuffled update products with explicit steps. They also exercise moment recurrences and finite regression examples.

Open the [reference implementation](pytorch/multi_epoch.py) or the test [`test_permutation_product`](tests/test_multi_epoch.py#L3).

## Scope

The number of useful epochs depends on the hypotheses. See the companion note for limits of several printed bounds. [Read the worked example.](https://github.com/MABS3D/ml-paper-counterexamples-lean/blob/main/docs/multi-epoch-sgd.md)

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.MultiEpochSGD.Proofs
python -m pytest -q Papers/MultiEpochSGD/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
