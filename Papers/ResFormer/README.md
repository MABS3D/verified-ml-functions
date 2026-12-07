# ResFormer

Reusing the first layer's values. [Paper on arXiv, version 5](https://arxiv.org/abs/2410.17897v5).

## What Lean proves

Lean proves that mixing identical values with complementary weights preserves them and that fixed attention weights distribute over a sum.

See [`tied_same`](Lean/ResFormer.lean#L10), [`attention_distrib`](Lean/ResFormer.lean#L11).

## What the tests check

Tests compare the paper's two free coefficients with a tied-coefficient variant and check a derivative.

Open the [reference implementation](pytorch/resformer.py) or the test [`test_paper_and_spec`](tests/test_resformer.py#L3).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.ResFormer.Proofs
python -m pytest -q Papers/ResFormer/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
