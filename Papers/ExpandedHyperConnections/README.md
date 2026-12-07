# Expanded Hyper-Connections

Routing through selected streams. [Paper on arXiv, version 1](https://arxiv.org/abs/2607.14530v1).

## What Lean proves

Lean proves that an inactive stream stays unchanged and gives an identity used by the fused update.

See [`inactive_unchanged`](Lean/XHC.lean#L18), [`flash_exact`](Lean/XHC.lean#L23).

## What the tests check

Tests compare two ways to compute the update and check packing and projection of routing directions.

Open the [reference implementation](pytorch/xhc.py) or the test [`test_full_flash_and_packing`](tests/test_xhc.py#L4).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.ExpandedHyperConnections.Proofs
python -m pytest -q Papers/ExpandedHyperConnections/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
