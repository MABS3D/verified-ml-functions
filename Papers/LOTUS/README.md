# LOTUS

Refining a state with a fixed input. [Paper on arXiv, version 2](https://arxiv.org/abs/2606.31779v2).

## What Lean proves

Lean computes the identity-map recurrence with repeated input and relates joint support to the supports of the individual steps.

See [`identity_loops`](Lean/Lotus.lean#L6), [`support_product`](Lean/Lotus.lean#L11).

## What the tests check

Tests check the fixed prefix, the two loss masks and conditional-entropy identities.

Open the [reference implementation](pytorch/lotus.py) or the test [`test_fixed_prefix_and_masks`](tests/test_lotus.py#L3).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.LOTUS.Proofs
python -m pytest -q Papers/LOTUS/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
