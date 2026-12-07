# Hybrid RoPE / NoPE

Combining local and global attention. [Paper on arXiv, version 2](https://arxiv.org/abs/2501.18795v2).

## What Lean proves

Lean proves that the dot product of two rotated coordinate pairs depends on their relative position.

See [`relative`](Lean/HybridRoPE.lean#L6), [`last_global`](Lean/HybridRoPE.lean#L12).

## What the tests check

The test checks rotations and attention masks for local and global layers, including positions inside a document.

Open the [reference implementation](pytorch/hybrid_rope.py) or the test [`test_relative_and_window`](tests/test_hybrid_rope.py#L3).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.HybridRoPE.Proofs
python -m pytest -q Papers/HybridRoPE/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
