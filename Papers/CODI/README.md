# CODI

Matching teacher and student states. [Paper on arXiv, version 3](https://arxiv.org/abs/2502.21074v3).

## What Lean proves

Lean proves that the state distance to itself is zero and that the reasoning loss splits across two lists.

See [`kd_self`](Lean/CODI.lean#L8), [`reason_split`](Lean/CODI.lean#L10).

## What the tests check

The test checks the detached teacher target and compares the loss with its separate terms.

Open the [reference implementation](pytorch/codi.py) or the test [`test_stopgrad_and_decomposition`](tests/test_codi.py#L3).

## Scope

The bilinear attention expansion uses distinct keys and values.

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.CODI.Proofs
python -m pytest -q Papers/CODI/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
