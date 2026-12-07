# AgentAbstain

Counting success on paired tasks. [Paper on arXiv, version 2](https://arxiv.org/abs/2607.10059v2).

## What Lean proves

Lean proves that the number of pairs where both decisions are correct is at most the size of either success set.

See [`paired_le`](Lean/Abstain.lean#L4), [`operational_block`](Lean/AbstainTheory.lean#L12).

## What the tests check

Tests check paired scores and the case where no answerable task succeeds. The conditional score is undefined in that case.

Open the [reference implementation](pytorch/abstain.py) or the test [`test_paired_metric_and_vacuous_action`](tests/test_abstain.py#L2).

## Scope

These are calculations on verdicts already supplied by an evaluator.

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.AgentAbstain.Proofs
python -m pytest -q Papers/AgentAbstain/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
