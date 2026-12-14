# Emergent Symbols or Reasoning Shortcuts?

[Paper 2612.06114v3](https://arxiv.org/abs/2612.06114v3) · [Lean](Lean/Equations.lean) · [PyTorch](pytorch/equations.py) · [Tests](tests/test_symbolshortcuts.py)

| Source | Lean entry points | PyTorch entry points |
| --- | --- | --- |
| §§3–4.1 and Appendix A | `prompt` `equivariant` `agree` `count` `slots` | `prompt` `count_solutions` `class_types` `augment_covers` |
| §§4.2–4.3, Theorems 4.4–4.5 | `unpin` `biasRisk` `pairHit` `bounds` `semantic` `fixed_program` `interchange_code` | `exposure` `semantic_loss` `pinned` |
| §§4.4–5 and Appendices A–D | `steer` `swap` `code` `leverage` `codeBound` `distance` `preference` | `interchange` `role_code` `compare` `steering` `preference` |
| Appendices A.5, B and C, shortcut controls and emergence | `lookupScore` `expo` `slope` `meets` | `lookup_accuracy` `emergence` `exponent` |

Coverage is a property of the specified token classes and the supplied set of witnesses. Counts for slots and roles use arbitrary precision. Exposure formulas assume independent draws, including the biased variant in the appendix. The projected interchange expects a row-orthonormal basis. The proofs give a fixed-program equivalence, the implication from successful interchange to role separation, and the semantic-loss identity for an injective answer map. They do not prove all classification and dimension theorems.

The [source index](math-index.csv) records 884 MathML occurrences in the [versioned HTML](https://arxiv.org/html/2612.06114v3). SHA-256 covers HTML-decoded alt text with whitespace collapsed. Inline symbols, repetitions and settings count as occurrences. This inventory is independent of the implemented calculations above. Only the statements marked as theorems have Lean proofs.

## Equation lookup

Each group links to its first occurrence in the source index. The labels follow the HTML identifiers, including unnumbered displays (Ex) and split lines. Links in the last two columns locate the relevant calculation, including hypotheses or bound terms when the paper gives a derivation.

| Group | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| [S3.Ex1](math-index.csv#L16) | Two substitutions | [prompt](Lean/Equations.lean#L9) | [prompt](pytorch/equations.py#L8) |
