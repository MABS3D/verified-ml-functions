# Quagmires in SFT–RL

Evaluating checkpoints on held-out examples. [Paper on arXiv, version 1](https://arxiv.org/abs/2510.01624v1).

## What Lean proves

Lean specifies the pass-at-k estimator, including the case with no observed successes.

See [`no_success`](Lean/Quagmires.lean#L5), [`subsets_passAt`](Lean/QuagmiresCounting.lean#L7).

## What the tests check

The test computes pass-at-k for two small groups and checks which log probabilities count toward held-out loss.

Open the [reference implementation](pytorch/quagmires.py) or the test [`test_metrics_on_holdout`](tests/test_quagmires.py#L3).

## Scope

The optional entropy threshold in the checkpoint selector is an implementation choice.

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.Quagmires.Proofs
python -m pytest -q Papers/Quagmires/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
