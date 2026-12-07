# MIR and SoftQ

Masking context and counting repeated data. [Paper on arXiv, version 2](https://arxiv.org/abs/2606.06888v2).

## What Lean proves

Lean proves the first-epoch identity for effective data and bounds the exponent used in the scaling law. Additional results concern the paper's small context model.

See [`first_epoch`](Lean/MIR.lean#L8), [`sublinear`](Lean/MIR.lean#L9).

## What the tests check

Tests check masks, effective counts, fits and the minimizer in the specified model.

Open the [reference implementation](pytorch/mir.py) or the test [`test_mask_and_scaling`](tests/test_mir.py#L3).

## Scope

These results do not establish a memorization law for a trained transformer.

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.MIR.Proofs
python -m pytest -q Papers/MIR/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
