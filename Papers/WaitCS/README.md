# When Do Two Hops Suffice? Learning Reusable Composition in Looped Transformers

[Paper 2612.15632v1](https://arxiv.org/abs/2612.15632v1) · [Lean](Lean/Equations.lean) · [PyTorch](pytorch/equations.py) · [Tests](tests/test_waitcs.py)

| Source | Lean entry points | PyTorch entry points |
| --- | --- | --- |
| §§2–3, Eqs. 1–3 | `chain` `recur` `roles` `noise` `cs` `objective` | `chain` `role_masks` `construct` `consistency` `objective` |
| Appendix B, Eqs. 4–7 | `predecessor` `expected` `mode` `anchor` `displacement` | `predecessor` `shallow` `displacement` |
| §§5–6 and Appendices C–G, Eqs. 8–9 | `project` `recovery` `center` `drift` `ratio` `rho` `mixing` `noiseFloor` | `recovery` `diagnostics` `distance_ratio` `rotate_towards` `mix` |
| Appendices B, E.6 and G, labels, perturbation probes and timing | `shallowCE` `sampleAnchor` `relativeError` `waitingDrift` `arc` `tolerance` | `relative_error` `drift_scale` `scheduled_loss` `shallow` `rotate_towards` |

Sequence positions start at zero for the root. q counts completed relations. Loss 3 divides by every nonfrontier position including the root, even for an empty wait set. Diagnostic 9 averages only over waiting positions and skips empty masks. Noise affects completed and waiting positions, while the constructed clean input and target are detached. Shallow targets are supplied for aligned slots, with the original input retained through each local clock's start. The PyTorch block should be causal. The role masks and prescribed replacement schedule are specific to synthetic chains.

The [source index](math-index.csv) records 1041 MathML occurrences in the [versioned HTML](https://arxiv.org/html/2612.15632v1). SHA-256 covers HTML-decoded alt text with whitespace collapsed. Inline symbols, repetitions and settings count as occurrences. This inventory is independent of the implemented calculations above. Only the statements marked as theorems have Lean proofs.

## Equation lookup

Each group links to its first occurrence in the source index. The labels follow the HTML identifiers, including unnumbered displays (Ex) and split lines. Links in the last two columns locate the relevant calculation, including hypotheses or bound terms when the paper gives a derivation.

| Group | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| [S2.E1](math-index.csv#L41) | Relation chain | [chain](Lean/Equations.lean#L9) | [chain](pytorch/equations.py#L8) |
| [S3.E2](math-index.csv#L49) | Iterating the supplied block | [recur](Lean/Equations.lean#L11) | [shallow](pytorch/equations.py#L69) |
| [S3.E3](math-index.csv#L69) | Masked preservation loss | [cs](Lean/Equations.lean#L17) | [consistency](pytorch/equations.py#L41) |
| [A2.E4](math-index.csv#L328) | Entity expectation | [predecessor](Lean/Equations.lean#L24) | [predecessor](pytorch/equations.py#L61) |
| [A2.E5](math-index.csv#L333) | Mode and root conditions | [mode](Lean/Equations.lean#L27) | [predecessor](pytorch/equations.py#L61) |
| [A2.E6](math-index.csv#L347) | Shallow anchor | [anchor](Lean/Equations.lean#L30) | [shallow](pytorch/equations.py#L69) |
| [A2.E7](math-index.csv#L362) | Relative squared displacement | [displacement](Lean/Equations.lean#L15) | [displacement](pytorch/equations.py#L37) |
| [A5.Ex1](math-index.csv#L509) | Relative displacement | [relativeError](Lean/Equations.lean#L70) | [relative_error](pytorch/equations.py#L135) |
| [A5.E8](math-index.csv#L567) | Prescribed frontier | [project](Lean/Equations.lean#L32) | [recovery](pytorch/equations.py#L89) |
| [A5.E9](math-index.csv#L570) | Nonempty waiting set | [recovery](Lean/Equations.lean#L34) | [recovery](pytorch/equations.py#L89) |
