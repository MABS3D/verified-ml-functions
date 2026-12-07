# Understanding Reasoning from Pretraining to Post-Training

Reading a fitted reward curve. [Paper on arXiv, version 3](https://arxiv.org/abs/2607.16097v3).

## What Lean proves

Lean proves the change per decade in the log-linear model and its value at the reference point.

See [`per_decade`](Lean/ReasonScaling.lean#L8), [`at_ref`](Lean/ReasonScaling.lean#L9).

## What the tests check

Tests check the slope of a fitted curve against automatic differentiation and compare it with its tangent line on a short interval.

Open the [reference implementation](pytorch/reason_scaling.py) or the test [`test_per_decade_derivative`](tests/test_reason_scaling.py#L3).

## Scope

The fitted curve is a model of measured results. Its coefficients need data.

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.ReasoningScaling.Proofs
python -m pytest -q Papers/ReasoningScaling/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
