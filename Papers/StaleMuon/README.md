# When Momentum Becomes Stale: Avoidable Forgetting in Muon at Language Model Data Switches

[Paper v1](https://arxiv.org/abs/2612.10927v1) · [Lean](Lean/Equations.lean) · [PyTorch](pytorch/equations.py) · [Tests](tests/test_stalemuon.py)

| Source | Lean entry points | PyTorch entry points |
| --- | --- | --- |
| §§3–4, Muon, shocks, inherited component and dose paths | `momentum` `nesterov` `update` `spectral` `history` `delta` `output` `shock` `effects` | `step` `polynomial` `spectral` `phi` `history` `delta` `doses` `effects` |
| Appendix B and diagnostics, orthogonal blocks, curvature, attenuation, exposure | `blockDelta` `normSplit` `curvature` `integralForm` `bound` `interval` `exposure` | `split` `diagnostics` `integral_form` `attenuation` `interval` `exposure` |

The spectral split assumes orthogonal row and column spaces. The integral accepts a quadrature rule. This is a Muon diagnostic. No NorMuon state is changed.

The [source index](math-index.csv) lists 457 MathML occurrences in the [HTML version](https://arxiv.org/html/2612.10927v1), including repeated symbols, settings and inline notation. The digest hashes the HTML-decoded alt text with whitespace collapsed to single spaces. An occurrence count does not prove coverage. Theorems in the Lean file specify exactly which identities have proofs.
