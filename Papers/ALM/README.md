# ALM

Aligning chunks across tokenizers. [Paper on arXiv, version 4](https://arxiv.org/abs/2503.20083v4).

## What Lean proves

Lean proves that joining two chunks adds their log probabilities and that binary KL divergence from a probability to itself is zero for an interior probability.

See [`join_chunk`](Lean/ALM.lean#L6), [`valid_debias`](Lean/ALM.lean#L10).

## What the tests check

Tests check equal byte spans under different tokenizations, including multibyte text, and evaluate the chunk and complement probabilities.

Open the [reference implementation](pytorch/alm.py) or the test [`test_byte_chunks_and_bernoulli`](tests/test_alm.py#L3).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.ALM.Proofs
python -m pytest -q Papers/ALM/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
