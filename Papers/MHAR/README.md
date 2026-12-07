# Multi-Head Attention Residuals

Mixing earlier layers by head. [Paper on arXiv, version 2](https://arxiv.org/abs/2607.27230v2).

## What Lean proves

Lean relates the one-head case to attention over earlier layers and counts the query coordinates across heads.

See [`one_head`](Lean/MHAR.lean#L20), [`query_cardinality`](Lean/MHAR.lean#L24).

## What the tests check

Tests compare one, two and four heads against an explicit calculation. They also compare a streaming calculation and the derivatives of the input, query and gain with automatic differentiation.

Open the [reference implementation](pytorch/mhar.py) or the test [`test_read_and_grad`](tests/test_mhar.py#L6).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.MHAR.Proofs
python -m pytest -q Papers/MHAR/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
