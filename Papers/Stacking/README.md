# Stacking Your Transformers

Copying and widening layers. [Paper on arXiv, version 2](https://arxiv.org/abs/2405.15319v2).

## What Lean proves

Lean proves depth and linear expansion identities for the stated constructions.

See [`double_depth`](Lean/Stacking.lean#L4), [`split_column`](Lean/Stacking.lean#L6).

## What the tests check

Tests check that copied layers have independent weights and compare a widened linear map with the original on corresponding inputs.

Open the [reference implementation](pytorch/stacking.py) or the test [`test_copy_and_function_preservation`](tests/test_stacking.py#L3).

## Scope

Extending that identity to a whole nonlinear block requires more work.

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.Stacking.Proofs
python -m pytest -q Papers/Stacking/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
