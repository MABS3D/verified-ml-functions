# Hyperloop Transformers

Mixing streams between loops. [Paper on arXiv, version 3](https://arxiv.org/abs/2604.21254v3).

## What Lean proves

Lean proves that copying a state into one or more streams and taking their mean recovers the original state.

See [`copy_mean`](Lean/Hyperloop.lean#L8), [`spec_depth`](Lean/Hyperloop.lean#L21).

## What the tests check

The test evaluates the mixing gates for several loops and checks that gradients reach the shared block.

Open the [reference implementation](pytorch/hyperloop.py) or the test [`test_gates_and_shared_grad`](tests/test_hyperloop.py#L4).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.Hyperloop.Proofs
python -m pytest -q Papers/Hyperloop/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
