# Tensorizing Engram: Sharing Latents Across N-Gram Embeddings is Beneficial in LLMs

[Paper 2606.08347v1](https://arxiv.org/abs/2606.08347v1) · [Lean](Lean/Equations.lean) · [PyTorch](pytorch/equations.py) · [Tests](tests/test_tensorizedengram.py)

| Source | Lean entry points | PyTorch entry points |
| --- | --- | --- |
| §3, Eqs. 1–5 | `mode` `cp` `denseSize` `cpSize` `concatHeads` `engramGate` | `mode_product` `cp_entry` `engram` |
| §4, Eqs. 6–12 | `absorb` `suffix` `embedding` `fused` `key` | `TNGram` `latents` |
| Eq. 13, Appendix A, Eqs. 14–17 | `extraction` `spanning` `suffix_span` | `suffix_coefficients` |
| §5 and Appendix D, Eqs. 18–19 | `bpb` `signedGate` `causal` | `bpb` `TNGram` |
| §4.3 and Appendix A, dimension check and spanning witness | `leftInverse` `spans_of_inverse` | `absorb` `suffix_coefficients` |

**Dimension convention for page 4, Eqs. 6–9.** The token mode in Eq. 6 has size V. The text next to Eq. 7 declares a rank-length contraction vector and writes a product with A of shape V × R. That product would have length V. We use a vocabulary-length vector c and the rank-length result Aᵀc, equivalent to the weighted row sum in Appendix A. Eq. 9 can directly learn this absorbed vector. The rectangular test uses V = 5 and R = 3. This observation concerns the printed notation only.

Lean derives the row-spanning property from a supplied left inverse and proves the suffix identity before nonlinear normalization. In PyTorch the direct learned map combines all orders. Left padding uses a caller-selected vocabulary row. The forward pass returns the memory contribution with unit RMS gains.

The [source index](math-index.csv) records 393 MathML occurrences in the [versioned HTML](https://arxiv.org/html/2606.08347v1). SHA-256 covers HTML-decoded alt text with whitespace collapsed. Inline symbols, repetitions and settings count as occurrences. This inventory is independent of the implemented calculations above. Only the statements marked as theorems have Lean proofs.

## Equation lookup

Each group links to its first occurrence in the source index. The labels follow the HTML identifiers, including unnumbered displays (Ex) and split lines. Links in the last two columns locate the relevant calculation, including hypotheses or bound terms when the paper gives a derivation.

| Group | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| [S3.E1](math-index.csv#L92) | A mode fiber | [mode](Lean/Equations.lean#L9) | [mode_product](pytorch/equations.py#L9) |
| [S3.E2](math-index.csv#L96) | CP tensor by entries | [cp](Lean/Equations.lean#L10) | [cp_entry](pytorch/equations.py#L13) |
| [S3.E3](math-index.csv#L97) | Scalar coordinate | [cp](Lean/Equations.lean#L10) | [cp_entry](pytorch/equations.py#L13) |
| [S3.E4](math-index.csv#L123) | Concatenated head layout | [concatHeads](Lean/Equations.lean#L14) | [engram](pytorch/equations.py#L33) |
| [S3.E5](math-index.csv#L131) | Sigmoid on normalized states | [engramGate](Lean/Equations.lean#L15) | [engram](pytorch/equations.py#L33) |
| [S4.E6](math-index.csv#L173) | Uncontracted product in rank space | [suffix](Lean/Equations.lean#L17) | [latents](pytorch/equations.py#L54) |
| [S4.E7](math-index.csv#L195) | Vocabulary contraction | [absorb](Lean/Equations.lean#L16) | [absorb](pytorch/equations.py#L76) |
| [S4.E8](math-index.csv#L204) | Absorbed factors | [suffix](Lean/Equations.lean#L17) | [latents](pytorch/equations.py#L54) |
| [S4.E9](math-index.csv#L212) | Suffix products | [suffix](Lean/Equations.lean#L17) | [latents](pytorch/equations.py#L54) |
| [S4.E10](math-index.csv#L221) | Order scale and RMS | [embedding](Lean/Equations.lean#L19) | [forward](pytorch/equations.py#L63) |
| [S4.E11](math-index.csv#L237) | Fused linear map | [fuse_correct](Lean/Equations.lean#L37) | [fused_projection](pytorch/equations.py#L83) |
| [S4.E12](math-index.csv#L243) | Direct key and value maps | [key](Lean/Equations.lean#L23) | [forward](pytorch/equations.py#L63) |
| [S4.E13](math-index.csv#L275) | Suffix identity | [suffix_span](Lean/Equations.lean#L28) | [suffix_coefficients](pytorch/equations.py#L19) |
| [A1.E14](math-index.csv#L351) | Suffix identity | [suffix_span](Lean/Equations.lean#L28) | [suffix_coefficients](pytorch/equations.py#L19) |
| [A1.E15](math-index.csv#L358) | Common product | [suffix](Lean/Equations.lean#L17) | [latents](pytorch/equations.py#L54) |
| [A1.E16](math-index.csv#L361) | Shared rank vector | [extraction](Lean/Equations.lean#L25) | [latents](pytorch/equations.py#L54) |
| [A1.E17](math-index.csv#L366) | Linearity in vocabulary weights | [absorption_check](Lean/Equations.lean#L64) | [absorb](pytorch/equations.py#L76) |
| [A4.E18](math-index.csv#L380) | Signed square-root gate | [signedGate](Lean/Equations.lean#L43) | [forward](pytorch/equations.py#L63) |
| [A4.E19](math-index.csv#L387) | Memory output | [causal](Lean/Equations.lean#L46) | [forward](pytorch/equations.py#L63) |
