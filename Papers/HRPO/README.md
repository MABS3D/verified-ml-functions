# HRPO

Switching between a token and a latent state. [Paper on arXiv, version 2](https://arxiv.org/abs/2505.18454v2).

## What Lean proves

Lean proves a normalization identity for the two mixing coefficients and gives the endpoint that selects the token.

See [`unit_pair`](Lean/HRPO.lean#L6), [`pure_token`](Lean/HRPO.lean#L9).

## What the tests check

The test checks where latent mixing is enabled and what happens outside the reasoning segment.

Open the [reference implementation](pytorch/hrpo.py) or the test [`test_hybrid_only_thinking`](tests/test_hrpo.py#L3).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.HRPO.Proofs
python -m pytest -q Papers/HRPO/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
