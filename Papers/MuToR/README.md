# MuToR

Inserting register tokens. [Paper on arXiv, version 1](https://arxiv.org/abs/2505.10518v1).

## What Lean proves

Lean specifies which tokens a register can see and where its prediction target sits.

See [`regular_view`](Lean/MuToR.lean#L8), [`at_target_predecessor`](Lean/MuToR.lean#L13).

## What the tests check

Tests construct a short interleaved sequence, check its targets and compare attention on ordinary tokens before and after the registers are inserted.

Open the [reference implementation](pytorch/mutor.py) or the test [`test_figure_and_targets`](tests/test_mutor.py#L3).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.MuToR.Proofs
python -m pytest -q Papers/MuToR/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
