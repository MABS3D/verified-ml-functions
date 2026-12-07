# Coconut

Feeding a hidden state back as input. [Paper on arXiv, version 4](https://arxiv.org/abs/2412.06769v4).

## What Lean proves

Lean proves how many positions a run of continuous steps adds to the prefix.

See [`length_roll`](Lean/Coconut.lean#L6).

## What the tests check

The test follows the gradient through three continuous states and checks which text positions contribute to the loss.

Open the [reference implementation](pytorch/coconut.py) or the test [`test_continuous_path`](tests/test_coconut.py#L3).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.Coconut.Proofs
python -m pytest -q Papers/Coconut/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
