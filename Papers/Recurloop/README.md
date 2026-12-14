# Recurloop Transformer: Superposition Across Depth and Tokens

[Paper v1](https://arxiv.org/abs/2612.03907v1) · [Lean](Lean/Equations.lean) · [PyTorch](pytorch/equations.py) · [Tests](tests/test_recurloop.py)

| Source | Lean entry points | PyTorch entry points |
| --- | --- | --- |
| §§3–4, equations 1–5 and algorithms 1–2 | `gate` `feedback` `augmented` `pass` `supervised` `truncated` | `fuse` `recurrence` `passes` `supervised` `depths` `periodic` |
| Appendices 9–10, per-step work, matching, regressions and diagnostic ratios | `q` `work` `recurCost` `cumulative` `firstMatch` `rSquared` `dvr` `adjusted` | `work` `costs` `cumulative` `regression` `diagnostics` `adjusted` `accounting` |

The core, projections and readout are supplied operators. Noise and depth draws are inputs to the deterministic Lean recurrence. The reference executes different depths per example.

The [source index](math-index.csv) lists 954 MathML occurrences in the [HTML version](https://arxiv.org/html/2612.03907v1), including repeated symbols, settings and inline notation. The digest hashes the HTML-decoded alt text with whitespace collapsed to single spaces. An occurrence count does not prove coverage. Theorems in the Lean file specify exactly which identities have proofs.
