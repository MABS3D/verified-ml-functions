# FlashLoop: Fast and Memory-Efficient Looped Transformers via Lazy Updates

[Paper 2609.29812v2](https://arxiv.org/abs/2609.29812v2) · [Lean](Lean/Equations.lean) · [PyTorch](pytorch/equations.py) · [Tests](tests/test_flashloop.py)

| Source | Lean entry points | PyTorch entry points |
| --- | --- | --- |
| §§3–4, Eqs. 1–4 | `recur` `probs` `output` `correction` `reconstruct` | `attend` `sparse_step` `reconstruct` |
| Appendix D, Eqs. 5–8 | `score` `topK` `selectedMass` `correction` `activeResidual` | `active_tokens` `sparse_step` `residual_update` |
| Appendices E–F | `dequant` `scale` | `pack4` `unpack4` `residual_update` |
| Appendix E, min–max quantization and payload | `encode4` `decode4` `pack4` | `pack4` `unpack4` |

The reference processes a single decode query and its causal keys. Pass the selected indices and their global mass to the next step. A quantized residual always uses the previous reconstruction. Axis 0 groups times for keys, axis 1 groups channels for values. For half-way INT4 ties the reference rounds upward. The high-precision tail is copied in the input dtype. This implements the approximation and packing on ordinary tensors, without the authors' custom GPU kernels or any latency guarantee.

The [source index](math-index.csv) records 117 MathML occurrences in the [versioned HTML](https://arxiv.org/html/2609.29812v2). SHA-256 covers HTML-decoded alt text with whitespace collapsed. Inline symbols, repetitions and settings count as occurrences. This inventory is independent of the implemented calculations above. Only the statements marked as theorems have Lean proofs.

## Equation lookup

Each group links to its first occurrence in the source index. The labels follow the HTML identifiers, including unnumbered displays (Ex) and split lines. Links in the last two columns locate the relevant calculation, including hypotheses or bound terms when the paper gives a derivation.

| Group | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| [S3.E1](math-index.csv#L11) | Dense recurrence | [recur](Lean/Equations.lean#L9) | [unroll](pytorch/equations.py#L70) |
| [S3.E2](math-index.csv#L19) | Attention for one decode token | [output](Lean/Equations.lean#L12) | [attend](pytorch/equations.py#L14) |
| [S3.E3](math-index.csv#L25) | Mass-preserving correction | [correction](Lean/Equations.lean#L14) | [sparse_step](pytorch/equations.py#L19) |
| [S4.E4](math-index.csv#L31) | Reconstructed feedback | [reconstruct](Lean/Equations.lean#L16) | [reconstruct](pytorch/equations.py#L51) |
| [A4.E5](math-index.csv#L73) | Nested active set | [topK](Lean/Equations.lean#L20) | [active_tokens](pytorch/equations.py#L7) |
| [A4.E6](math-index.csv#L90) | Budget and global mass | [selectedMass](Lean/Equations.lean#L23) | [sparse_step](pytorch/equations.py#L19) |
| [A4.E7](math-index.csv#L99) | Reused previous output | [correction](Lean/Equations.lean#L14) | [sparse_step](pytorch/equations.py#L19) |
| [A4.E8](math-index.csv#L111) | Quantized active updates | [activeResidual](Lean/Equations.lean#L24) | [residual_update](pytorch/equations.py#L58) |
