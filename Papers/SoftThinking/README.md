# Soft Thinking

Averaging candidate token embeddings. [Paper on arXiv, version 1](https://arxiv.org/abs/2505.15778v1).

## What Lean proves

Lean proves that taking an expectation before an affine map gives the same answer as averaging its outputs.

See [`affine_exact`](Lean/SoftThinking.lean#L12), [`quadratic_gap`](Lean/SoftThinkingTheory.lean#L31).

## What the tests check

Tests check the mean embedding and stopping counter. They also compare discrete paths with a mean-embedding approximation.

Open the [reference implementation](pytorch/softthinking.py) or the test [`test_barycenter_and_reset`](tests/test_softthinking.py#L3).

## Scope

For a nonlinear map the two orders of evaluation can give different answers.

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.SoftThinking.Proofs
python -m pytest -q Papers/SoftThinking/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
