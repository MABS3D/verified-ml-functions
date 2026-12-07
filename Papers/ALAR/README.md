# ALAR

Scoring latent and visible actions. [Paper on arXiv, version 1](https://arxiv.org/abs/2606.02871v1).

## What Lean proves

Lean bounds the fraction of latent turns when their count is at most the total. It also calculates the reward difference for the format rule.

See [`fraction_range`](Lean/ALAR.lean#L9), [`format_gap`](Lean/ALAR.lean#L7).

## What the tests check

The test checks rewards and verifies exactly which positions receive a gradient from the action loss.

Open the [reference implementation](pytorch/alar.py) or the test [`test_rewards_and_masking`](tests/test_alar.py#L3).

## Scope

The length factor is an explicit input.

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.ALAR.Proofs
python -m pytest -q Papers/ALAR/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
