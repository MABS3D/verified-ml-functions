# CompleteP

Scaling weights and updates. [Paper on arXiv, version 4](https://arxiv.org/abs/2505.01618v4).

## What Lean proves

Lean expands a two-weight update and proves a variance recurrence under the specified model assumptions. The folder also includes the Gaussian initialization analysis.

See [`complete_order`](Lean/CompleteP.lean#L13), [`complete_lr`](Lean/CompleteP.lean#L14).

## What the tests check

Tests check the width and depth multipliers, higher-order terms and finite-width calculations.

Open the [reference implementation](pytorch/completep.py) or the test [`test_table_one`](tests/test_completep.py#L3).

## Scope

Transferring a learning rate to a different architecture or optimizer needs a separate experiment. See the companion note for the indexing issue in equation (10). [Read the worked example.](https://github.com/MABS3D/ml-paper-counterexamples-lean/blob/main/docs/completep.md)

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.CompleteP.Proofs
python -m pytest -q Papers/CompleteP/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
