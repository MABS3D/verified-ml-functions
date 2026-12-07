# DeepLook

Scoring and pruning candidate answers. [Paper on arXiv, version 2](https://arxiv.org/abs/2607.22602v2).

## What Lean proves

Lean bounds the adaptive ratio and proves when a latched decision is released.

See [`ratio_bounded`](Lean/DeepLook.lean#L13), [`release`](Lean/DeepLook.lean#L16).

## What the tests check

Tests exercise scoring, pruning and the decoding budget on small examples.

Open the [reference implementation](pytorch/deeplook.py) or the test [`test_scoring_and_pruning`](tests/test_deeplook.py#L3).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.DeepLook.Proofs
python -m pytest -q Papers/DeepLook/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
