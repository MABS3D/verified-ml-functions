# Gated Attention

Applying a gate to attention. [Paper on arXiv, version 1](https://arxiv.org/abs/2505.06708v1).

## What Lean proves

Lean proves that a zero input to a multiplicative sigmoid gate halves each value. It also proves a linear recombination identity.

See [`zero_gate`](Lean/GatedAttention.lean#L14), [`linear_read`](Lean/GatedAttention.lean#L20).

## What the tests check

The test computes each of four heads on its causal prefix and checks the output and gradients against PyTorch attention.

Open the [reference implementation](pytorch/gated_attention.py) or the test [`test_g1_explicit_heads`](tests/test_gated_attention.py#L7).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.GatedAttention.Proofs
python -m pytest -q Papers/GatedAttention/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
