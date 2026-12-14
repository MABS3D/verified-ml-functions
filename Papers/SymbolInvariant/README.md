# Names Don't Matter: Symbol-Invariant Transformer for Open-Vocabulary Learning

[Paper 2601.23169v2](https://arxiv.org/abs/2601.23169v2) · [Lean](Lean/Equations.lean) · [PyTorch](pytorch/equations.py) · [Tests](tests/test_symbolinvariant.py)

| Source | Lean entry points | PyTorch entry points |
| --- | --- | --- |
| §§3–5 and Appendix B, Eqs. 1–6 | `renamed` `consistency` `variations` `perStream` `aggregate` `aggregate_reindex` | `consistency` `variants` `aggregate` |
| Appendix A, Algorithms 1–5 | `encode` `residual` `stage` `aggregate` `project` | `embed` `aggregate` `StreamLayer` `project` |
| Appendix C, Eqs. 7–8 | `Formula` `holds` | `evaluate` |
| Stream composition and decoder cross-attention | `selfStage` `cross` `decoder` `stage_reindex` | `StreamLayer` |

A sequence uses compact local symbol IDs after its fixed vocabulary. Provide the same stream set to the encoder and decoder. There is one dummy stream for zero interchangeable tokens. The aggregate is the mean at base tokens and the unique owner at other positions. Equivariance concerns logits in deterministic evaluation. Ties in discrete decoding require a separate tie rule. The Lean proof covers reindexing at a single position. The LTL helper checks a supplied ultimately periodic trace.

The [source index](math-index.csv) records 293 MathML occurrences in the [versioned HTML](https://arxiv.org/html/2601.23169v2). SHA-256 covers HTML-decoded alt text with whitespace collapsed. Inline symbols, repetitions and settings count as occurrences. This inventory is independent of the implemented calculations above. Only the statements marked as theorems have Lean proofs.

## Equation lookup

Each group links to its first occurrence in the source index. The labels follow the HTML identifiers, including unnumbered displays (Ex) and split lines. Links in the last two columns locate the relevant calculation, including hypotheses or bound terms when the paper gives a derivation.

| Group | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| [S4.E1](math-index.csv#L43) | Inverse renaming | [renamed](Lean/Equations.lean#L9) | [inverse_predictions](pytorch/equations.py#L109) |
| [S5.E2](math-index.csv#L68) | Distinct canonical predictions | [consistency](Lean/Equations.lean#L11) | [consistency](pytorch/equations.py#L12) |
| [A2.E3](math-index.csv#L201) | Independent stream operations | [per_reindex](Lean/Equations.lean#L26) | [StreamLayer](pytorch/equations.py#L42) |
| [A2.E4](math-index.csv#L205) | Base-token average | [aggregate](Lean/Equations.lean#L15) | [aggregate](pytorch/equations.py#L29) |
| [A2.E5](math-index.csv#L207) | Owner restoration | [aggregate](Lean/Equations.lean#L15) | [aggregate](pytorch/equations.py#L29) |
| [A2.E6](math-index.csv#L215) | Permutation-invariant aggregate | [aggregate_reindex](Lean/Equations.lean#L29) | [aggregate](pytorch/equations.py#L29) |
| [A3.E7](math-index.csv#L238) | Boolean grammar | [Formula](Lean/Equations.lean#L45) | [evaluate](pytorch/equations.py#L82) |
| [A3.E8](math-index.csv#L253) | Temporal semantics on cyclic traces | [holds](Lean/Equations.lean#L56) | [evaluate](pytorch/equations.py#L82) |
