# Engram

Looking up past tokens. [Paper on arXiv, version 2](https://arxiv.org/abs/2601.07372v2).

## What Lean proves

Lean proves that changing future inputs cannot change an earlier output. It also bounds the real-valued sigmoid gate.

See [`forward_causal`](Lean/Engram.lean#L127), [`gate_range`](Lean/Engram.lean#L44).

## What the tests check

The test rebuilds each hash address and convolution tap one time step at a time. It checks document boundaries, two branches and the sparse gradient of the lookup table.

Open the [reference implementation](pytorch/engram.py) or the test [`test_lookup_and_convolution_reference`](tests/test_engram.py#L19).

## Scope

The reference follows the equations in the paper. A floating-point sigmoid can round to either endpoint.

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.Engram.Proofs
python -m pytest -q Papers/Engram/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
