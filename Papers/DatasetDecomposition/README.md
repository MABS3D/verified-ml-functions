# Dataset Decomposition

Packing documents without losing tokens. [Paper on arXiv, version 2](https://arxiv.org/abs/2405.13226v2).

## What Lean proves

Lean proves that decomposing a document preserves its total length and that divisible batches keep the specified token count.

See [`conserve`](Lean/Decomposition.lean#L11), [`constant_tokens`](Lean/Decomposition.lean#L22).

## What the tests check

Tests check the segment cover, the context calculation and the boundary mask.

Open the [reference implementation](pytorch/decomposition.py) or the test [`test_cover_and_context`](tests/test_decomposition.py#L3).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.DatasetDecomposition.Proofs
python -m pytest -q Papers/DatasetDecomposition/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
