# REOPOLD

Selecting token-level distillation credit. [Paper on arXiv, version 2](https://arxiv.org/abs/2603.11137v2).

## What Lean proves

Lean proves the sign of the credit floor and when an early selected credit passes through unchanged.

See [`floor_neg`](Lean/Reopold.lean#L8), [`early_unclipped`](Lean/Reopold.lean#L10).

## What the tests check

Tests check token selection, the score identity and the effect of holding token credit fixed during differentiation.

Open the [reference implementation](pytorch/reopold.py) or the test [`test_selection_and_score_identity`](tests/test_reopold.py#L3).

## Scope

A frozen-credit update can differ from differentiating the written sequence objective. The companion note gives a worked example. [Read the worked example.](https://github.com/MABS3D/ml-paper-counterexamples-lean/blob/main/docs/relaxed-on-policy-distillation.md)

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.REOPOLD.Proofs
python -m pytest -q Papers/REOPOLD/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
