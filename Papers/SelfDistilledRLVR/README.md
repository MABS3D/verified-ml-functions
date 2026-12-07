# Self-Distilled RLVR

Assigning credit to individual tokens. [Paper on arXiv, version 2](https://arxiv.org/abs/2604.03128v2).

## What Lean proves

Lean proves that the credit factor stays positive when epsilon is below one and derives the sign of the resulting credit.

See [`factor_pos`](Lean/RLSD.lean#L6), [`direction`](Lean/RLSD.lean#L8).

## What the tests check

Tests check the direction of the update and a decomposition of KL divergence.

Open the [reference implementation](pytorch/rlsd.py) or the test [`test_direction_and_decomposition`](tests/test_rlsd.py#L3).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.SelfDistilledRLVR.Proofs
python -m pytest -q Papers/SelfDistilledRLVR/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
