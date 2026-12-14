# Loop Deeper or Branch Wider? Final-Loop Mixtures for Looped Language Models

[Paper v1](https://arxiv.org/abs/2612.04683v1) · [Lean](Lean/Equations.lean) · [PyTorch](pytorch/equations.py) · [Tests](tests/test_finalloopmixtures.py)

| Source | Lean entry points | PyTorch entry points |
| --- | --- | --- |
| §§2–3, equations 1–4, branch offsets and probability mixture | `hidden` `residual` `weighted` `offset` `branch` `gates` `mix` | `hidden` `residual` `weighted` `FinalMixture` `mixture` |
| Appendices, temperature, initialization, cost, Gaussian expansion, equations 5–6 | `calibrate` `initStd` `costs` `localObjectives` `fisherPenalty` `nll` `lossBounds` `differential` | `calibration` `schedule` `costs` `local_objectives` `fisher_penalty` `diagnostics` `differential` |

The reference mixes in log space. The input readout includes normalization. Local expansions give the displayed approximants only. Bounds and derivative identities are tested numerically.

The [source index](math-index.csv) lists 1097 MathML occurrences in the [HTML version](https://arxiv.org/html/2612.04683v1), including repeated symbols, settings and inline notation. The digest hashes the HTML-decoded alt text with whitespace collapsed to single spaces. An occurrence count does not prove coverage. Theorems in the Lean file specify exactly which identities have proofs.
