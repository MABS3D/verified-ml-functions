# Looped Transformers under the Jacobian Lens: Does the Global Workspace Survive Recurrence?

[Paper 2609.01924v2](https://arxiv.org/abs/2609.01924v2) · [Lean](Lean/Equations.lean) · [PyTorch](pytorch/equations.py) · [Tests](tests/test_jacobianlens.py)

| Source | Lean entry points | PyTorch entry points |
| --- | --- | --- |
| §2, Eqs. 1–2 | `average` `readout` `direction` `transfer` | `mean_jacobian` `readout` `directions` `transfer` |
| §§3–6 and Appendix B | `ouro` `huginn` `rank` `margin` `projection` `cancel` `erase` `occupied` `pursuit` | `readout` `margin` `dynamics` `erase` `pursuit` |
| Appendix B, persistence and rank diagnostics | `readable` `rank` | `recovery` `readout` |

The caller supplies the source-to-target computation with all side inputs fixed. Average the same-position Jacobian over examples separately at each target depth. Fold any desired target normalization into the function. Rows of the unembedding are token vectors. The editing directions require nonzero pullbacks. The pursuit helper uses a greedy support and a least-squares line search along the restricted gradient. The large-model probes and fitted nonlinear control require independent data.

The [source index](math-index.csv) records 35 MathML occurrences in the [versioned HTML](https://arxiv.org/html/2609.01924v2). SHA-256 covers HTML-decoded alt text with whitespace collapsed. Inline symbols, repetitions and settings count as occurrences. This inventory is independent of the implemented calculations above. Only the statements marked as theorems have Lean proofs.

## Equation lookup

Each group links to its first occurrence in the source index. The labels follow the HTML identifiers, including unnumbered displays (Ex) and split lines. Links in the last two columns locate the relevant calculation, including hypotheses or bound terms when the paper gives a derivation.

| Group | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| [S2.E1](math-index.csv#L5) | Empirical Jacobian expectation | [average](Lean/Equations.lean#L9) | [mean_jacobian](pytorch/equations.py#L6) |
| [S2.E2](math-index.csv#L12) | Clamp-transfer edit | [transfer](Lean/Equations.lean#L14) | [transfer](pytorch/equations.py#L27) |
