# Ouro

Deciding at which step to exit. [Paper on arXiv, version 6](https://arxiv.org/abs/2510.25741v6).

## What Lean proves

Lean proves that the exit masses sum to one when the last step receives all the remaining mass.

See [`normalized`](Lean/Ouro.lean#L14), [`coverage`](Lean/Ouro.lean#L43).

## What the tests check

Tests evaluate the exit probabilities and their gradients, then compare the graph construction with a direct reachability calculation.

Open the [reference implementation](pytorch/ouro.py) or the test [`test_probability_and_freeze`](tests/test_ouro.py#L5).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.Ouro.Proofs
python -m pytest -q Papers/Ouro/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
