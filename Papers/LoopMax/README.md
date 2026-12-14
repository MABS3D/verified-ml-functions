# LoopMax: Aggressive Speculative Decoding for Looped Transformers

[Paper v1](https://arxiv.org/abs/2612.11533v1) · [Lean](Lean/Equations.lean) · [PyTorch](pytorch/equations.py) · [Tests](tests/test_loopmax.py)

| Source | Lean entry points | PyTorch entry points |
| --- | --- | --- |
| §§3–4, equations 1–5, full prefix cache and distillation | `recur` `residual` `tokens` `attention` `distill` `blockLoss` | `recur` `residual` `tokens` `attention` `block_loss` |
| §4.2, shallow verification, acceptance mass and compute | `accept` `shallow` `accepted_mass` `correction` `verifyCost` | `accept` `verify` `verify_mass` `suffix_laws` `suffix_mass` `verify_cost` |

After an extension gate, use the shallow law for both suffix paths as in the released [sampler](https://github.com/haiquanlu/LoopMax/blob/0f9b5489c563179fa0377033804121858e9ea014/loopmax/inference/sampling.py#L91-L120). The by_origin diagnostic demonstrates a possible misreading. The finite argument concerns a marginal, with independent verification draws.

The [source index](math-index.csv) lists 490 MathML occurrences in the [HTML version](https://arxiv.org/html/2612.11533v1), including repeated symbols, settings and inline notation. The digest hashes the HTML-decoded alt text with whitespace collapsed to single spaces. An occurrence count does not prove coverage. Theorems in the Lean file specify exactly which identities have proofs.
