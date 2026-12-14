# What drives the emergence of symbolic mechanisms in large language models?

[Paper 2611.13270v1](https://arxiv.org/abs/2611.13270v1) · [Lean](Lean/Equations.lean) · [PyTorch](pytorch/equations.py) · [Tests](tests/test_symbolicmechanisms.py)

| Source | Lean entry points | PyTorch entry points |
| --- | --- | --- |
| §§3–5, Eqs. 1–2 and Appendix A | `center` `intervene` `flip` `binding` `bias` | `roles` `intervene` `flip_rate` `binding` `bias_pools` |
| Appendices A and E | `shared` `score` `mediation` `similarity` `weighted` | `shared` `mlp_attention` `mediation` `weighted_similarity` `binding_trials` |
| §2, matching prompts and joint layer PCA | `roleToken` `centered` `project` | `matched_prompts` `joint_pca` |

Role centroids are estimated on a separate set of prompts. The third-token intervention takes the full layer axis at once. Flip rate uses the exact opposite-rule target. The two binding controls separately permute slots and attributes. Head scores are standardized with the population deviation. GELU takes the standard normal CDF in Lean.

The [source index](math-index.csv) records 141 MathML occurrences in the [versioned HTML](https://arxiv.org/html/2611.13270v1). SHA-256 covers HTML-decoded alt text with whitespace collapsed. Inline symbols, repetitions and settings count as occurrences. This inventory is independent of the implemented calculations above. Only the statements marked as theorems have Lean proofs.

## Equation lookup

Each group links to its first occurrence in the source index. The labels follow the HTML identifiers, including unnumbered displays (Ex) and split lines. Links in the last two columns locate the relevant calculation, including hypotheses or bound terms when the paper gives a derivation.

| Group | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| [S3.E1](math-index.csv#L12) | Separate centroids | [center](Lean/Equations.lean#L9) | [roles](pytorch/equations.py#L7) |
| [S3.E2](math-index.csv#L15) | Role transfer | [intervene](Lean/Equations.lean#L10) | [intervene](pytorch/equations.py#L14) |
