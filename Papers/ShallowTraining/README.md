# Shallow Training, Deep Gains: Scaling Reward Fine-Tuning Across Depths in Looped Models

[Paper v1](https://arxiv.org/abs/2612.03067v1) · [Lean](Lean/Equations.lean) · [PyTorch](pytorch/equations.py) · [Tests](tests/test_shallowtraining.py)

| Source | Lean entry points | PyTorch entry points |
| --- | --- | --- |
| §3, equations 1–5, full and shallow policies | `execute` `substitute` `objective` `gain` `retained` `competence` | `execute` `objective` `metrics` |
| Experiments and appendices, partial rewards and comparisons | `reward` `cutoff` `paired` `nonInferior` | `reward` `qualified` `paired` |

Expected reward uses finite task and action sets. Supply paired resample indices and a margin for the empirical interval. Ratios require nonzero denominators.

The [source index](math-index.csv) lists 166 MathML occurrences in the [HTML version](https://arxiv.org/html/2612.03067v1), including repeated symbols, settings and inline notation. The digest hashes the HTML-decoded alt text with whitespace collapsed to single spaces. An occurrence count does not prove coverage. Theorems in the Lean file specify exactly which identities have proofs.
