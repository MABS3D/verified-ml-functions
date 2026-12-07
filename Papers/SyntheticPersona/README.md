# Synthetic Persona Pretraining

Scoring rotated answer choices. [Paper on arXiv, version 1](https://arxiv.org/abs/2608.13482v1).

## What Lean proves

Lean proves that undoing a rotation recovers the original choice and characterizes success under the threshold rule.

See [`rotate_index`](Lean/Persona.lean#L7), [`success_iff`](Lean/Persona.lean#L9).

## What the tests check

The test checks answer rotation and that synthetic text generation receives only the allowed prefix.

Open the [reference implementation](pytorch/persona.py) or the test [`test_rotation_and_prefix`](tests/test_persona.py#L3).

## Run this paper

From the [repository root](../../README.md), with the dependencies installed, run

```sh
lake --wfail build +Papers.SyntheticPersona.Proofs
python -m pytest -q Papers/SyntheticPersona/tests
```

[All Lean imports](Proofs.lean) · [Lean sources](Lean/) · [PyTorch and numerical references](pytorch/) · [All tests](tests/)
