# DAPO

Clipping policy updates and weighting tokens. [Paper on arXiv, version 2](https://arxiv.org/abs/2503.14476v2).

## What Lean proves

Lean bounds the length penalty between minus one and zero and proves that a zero advantage contributes zero to the surrogate.

See [`bounded_len`](Lean/DAPO.lean#L7), [`no_adv`](Lean/DAPO.lean#L9).

## What the tests check

The test checks asymmetric clipping, group filtering and the reduction over valid tokens.

Open the [reference implementation](pytorch/dapo.py) or the test [`test_asymmetric_clipping_on_both_sides`](tests/test_dapo.py#L11).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.DAPO.Proofs
python -m pytest -q Papers/DAPO/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
