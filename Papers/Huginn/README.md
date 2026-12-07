# Huginn

Repeating a shared block. [Paper on arXiv, version 2](https://arxiv.org/abs/2502.05171v2).

## What Lean proves

Lean proves that a recurrence can be split into two consecutive groups of steps.

See [`loop_split`](Lean/Huginn.lean#L6).

## What the tests check

The test checks the effect of truncating the gradient while keeping the starting state and the forward calculation fixed.

Open the [reference implementation](pytorch/huginn.py) or the test [`test_forward_truncation`](tests/test_huginn.py#L4).

## Scope

Sharing a cache across depths can change the stored states.

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.Huginn.Proofs
python -m pytest -q Papers/Huginn/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
