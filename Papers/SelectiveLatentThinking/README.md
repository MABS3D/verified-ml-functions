# Selective Latent Thinking

Accepting a draft prefix. [Paper on arXiv, version 2](https://arxiv.org/abs/2605.25745v2).

## What Lean proves

Lean proves that every accepted prefix element passes the specified test.

See [`safe_prefix`](Lean/Selective.lean#L5), [`dual_nonneg`](Lean/Selective.lean#L22).

## What the tests check

Tests check the threshold, the cost term and the joint probability of choosing a route and emitting a token. The routing test supplies hidden states directly.

Open the [reference implementation](pytorch/selective.py) or the test [`test_prefix_and_gate`](tests/test_selective.py#L3).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.SelectiveLatentThinking.Proofs
python -m pytest -q Papers/SelectiveLatentThinking/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
