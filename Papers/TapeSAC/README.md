# TapeSAC: Automated, Pareto-Optimal Fine-Grained Memory Management for Large Model Training

[Paper v1](https://arxiv.org/abs/2611.04897v1) · [Lean](Lean/Equations.lean) · [PyTorch](pytorch/equations.py) · [Tests](tests/test_tapesac.py)

| Source | Lean entry points | PyTorch entry points |
| --- | --- | --- |
| §3, equations 1–7, result coordinates, replay and block costs | `coord` `mandatory` `expand` `replay` `block` `total` `difference` | `coord` `mandatory` `replay` `total` |
| §3, equations 8–9 and algorithm 1, per-rank capacity and optimization | `capacity` `remaining` `budget` `feasible` `gain` `optimal` `materialize` | `capacity` `bucket` `frontier` `plan` `materialize` |

Use a topologically sorted tape and unique producers. The implementation computes the last missing demand and enumerates small frontiers exhaustively. Measured node costs and bucket baselines are inputs.

The [source index](math-index.csv) lists 299 MathML occurrences in the [HTML version](https://arxiv.org/html/2611.04897v1), including repeated symbols, settings and inline notation. The digest hashes the HTML-decoded alt text with whitespace collapsed to single spaces. An occurrence count does not prove coverage. Theorems in the Lean file specify exactly which identities have proofs.
