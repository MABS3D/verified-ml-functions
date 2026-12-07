# Attention Residuals

Combining two attention passes. [Paper on arXiv, version 1](https://arxiv.org/abs/2603.15031v1).

## What Lean proves

Lean proves the identity used to combine partial weighted sums and shows that an empty partial block adds no extra source.

See [`no_phantom_source`](Lean/AttnRes.lean#L13), [`merge_exact`](Lean/AttnRes.lean#L21).

## What the tests check

The tests compare the two-pass output and gradients with a direct calculation over the sources. They also check the operation counts.

Open the [reference implementation](pytorch/attnres.py) or the test [`test_two_phase_and_grads`](tests/test_attnres.py#L6).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.AttentionResiduals.Proofs
python -m pytest -q Papers/AttentionResiduals/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
