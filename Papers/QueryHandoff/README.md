# Cross-Loop Query Handoff: How Later Loops Redirect Two-Hop Retrieval in the Ouro Looped Language Models

[Paper 2610.34639v1](https://arxiv.org/abs/2610.34639v1) · [Lean](Lean/Equations.lean) · [PyTorch](pytorch/equations.py) · [Tests](tests/test_queryhandoff.py)

| Source | Lean entry points | PyTorch entry points |
| --- | --- | --- |
| §2 and Appendix B, Q/K/V and patching | `qkv` `patch` `phase` | `rotate` `qkv` `patch` |
| §§2–4, paired effects | `mean` `change` `gain` `retained` `damage` `rescue` | `composition` `freeze_stats` `rescue` `paired_interval` |
| §§5–8, crossed donors and natural prompts | `selectivity` `phase` `margin` | `crossed` `selectivity` `rotate` `candidate_margin` |
| Table 1 and §3, behavioral gate, §§5–6 and Appendix B | `eligible` `passes` | `behavioral_gate` `freeze_stats` `paired_interval` |

All accuracy differences are fractions. Question columns are two hops, first hop and second hop. Gain uses the maximum within a scene. Selective damage uses the larger aggregate one-hop loss. Patch separately at each matching layer and head, with the donor captured from a clean pass. Rotation uses split halves and caller-supplied frequencies. Apply the phase difference only to queries or keys. No pretrained Ouro weights are needed for these component tests.

The [source index](math-index.csv) records 287 MathML occurrences in the [versioned HTML](https://arxiv.org/html/2610.34639v1). SHA-256 covers HTML-decoded alt text with whitespace collapsed. Inline symbols, repetitions and settings count as occurrences. This inventory is independent of the implemented calculations above. Only the statements marked as theorems have Lean proofs.

## Equation lookup

Each group links to its first occurrence in the source index. The labels follow the HTML identifiers, including unnumbered displays (Ex) and split lines. Links in the last two columns locate the relevant calculation, including hypotheses or bound terms when the paper gives a derivation.

| Group | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| [S2.Ex1](math-index.csv#L36) | Query projection | [qkv](Lean/Equations.lean#L9) | [qkv](pytorch/equations.py#L16) |
| [S2.Ex2](math-index.csv#L38) | Key and value projections | [qkv](Lean/Equations.lean#L9) | [qkv](pytorch/equations.py#L16) |
| [S2.Ex3](math-index.csv#L53) | Gain within each scene | [gain](Lean/Equations.lean#L18) | [composition](pytorch/equations.py#L36) |
