# OPD²

Combining two distillation signals. [Paper on arXiv, version 1](https://arxiv.org/abs/2607.15161v1).

## What Lean proves

Lean proves a zero-mean property of the centered signal and checks the sign rule used to combine the signals.

See [`compatible`](Lean/DeltaDistill.lean#L7), [`center_zero`](Lean/DeltaDistill.lean#L11).

## What the tests check

Tests evaluate equal teachers, frozen teacher gradients and examples where the sign agreement changes the selected update.

Open the [reference implementation](pytorch/opd2.py) or the test [`test_sign_and_frozen_teachers`](tests/test_opd2.py#L3).

## Scope

A token update and the derivative of a loss over entire sequences can differ. [Read the worked example.](https://github.com/MABS3D/ml-paper-counterexamples-lean/blob/main/docs/on-policy-delta-distillation.md)

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.OPD2.Proofs
python -m pytest -q Papers/OPD2/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
