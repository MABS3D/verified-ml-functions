# Rectifying Latent Dynamics inside Looped Transformers

[Paper 2611.37814v1](https://arxiv.org/abs/2611.37814v1) · [Lean](Lean/Equations.lean) · [PyTorch](pytorch/equations.py) · [Tests](tests/test_latentrectification.py)

| Source | Lean entry points | PyTorch entry points |
| --- | --- | --- |
| §3, Eqs. 1–8 | `depth` `rate` `update` `rectify` | `RLD` `step` |
| Eqs. 9–11 and Algorithm 1 | `clip` `step` `roll` `nll` | `clip_update` `RLD` `sequence_loss` |
| Supplementary diagnostics for Fig. 4 | `movement` `driftCos` | `movement` |

The encoder and rectifier are three-linear-layer MLPs with GELU in this reference implementation. The decoder has no bias. The initial gate is one and the initial correction vanishes, but the clipping threshold can still change a large first update. Supply a frozen loop block and positive token counts. The loss averages tokens within each sequence before averaging examples. The additional movement diagnostic divides the raw L2 displacement by the preceding state norm and tracks direction by cosine similarity.

The [source index](math-index.csv) records 140 MathML occurrences in the [versioned HTML](https://arxiv.org/html/2611.37814v1). SHA-256 covers HTML-decoded alt text with whitespace collapsed. Inline symbols, repetitions and settings count as occurrences. This inventory is independent of the implemented calculations above. Only the statements marked as theorems have Lean proofs.

## Equation lookup

Each group links to its first occurrence in the source index. The labels follow the HTML identifiers, including unnumbered displays (Ex) and split lines. Links in the last two columns locate the relevant calculation, including hypotheses or bound terms when the paper gives a derivation.

| Group | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| [S3.E1](math-index.csv#L12) | Parallel update control | [step](Lean/Equations.lean#L17) | [step](pytorch/equations.py#L36) |
| [S3.E2](math-index.csv#L22) | Supplied recurrent block | [step](Lean/Equations.lean#L17) | [forward](pytorch/equations.py#L45) |
| [S3.E3](math-index.csv#L23) | Normalized state encoder | [depth](Lean/Equations.lean#L9) | [step](pytorch/equations.py#L36) |
| [S3.E4](math-index.csv#L24) | Bounded gate | [rate](Lean/Equations.lean#L13) | [step](pytorch/equations.py#L36) |
| [S3.E5](math-index.csv#L28) | Raw update | [step](Lean/Equations.lean#L17) | [step](pytorch/equations.py#L36) |
| [S3.E6](math-index.csv#L29) | Gated residual | [update](Lean/Equations.lean#L14) | [step](pytorch/equations.py#L36) |
| [S3.E7](math-index.csv#L34) | Residual correction | [rectify](Lean/Equations.lean#L15) | [step](pytorch/equations.py#L36) |
| [S3.E8](math-index.csv#L35) | Rectified gated update | [update](Lean/Equations.lean#L14) | [step](pytorch/equations.py#L36) |
| [S3.E9](math-index.csv#L65) | Per-token norm clipping | [clip](Lean/Equations.lean#L16) | [clip_update](pytorch/equations.py#L8) |
| [S3.E10](math-index.csv#L70) | Complete state update | [step](Lean/Equations.lean#L17) | [step](pytorch/equations.py#L36) |
| [S3.E11](math-index.csv#L78) | Per-example target mean | [nll](Lean/Equations.lean#L25) | [sequence_loss](pytorch/equations.py#L54) |
