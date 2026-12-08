# Arithmetic Residual Blocks

Eric Gilerson, *Don’t Learn What You Can Compute: Arithmetic Residual Blocks for Exact Arithmetic in Transformers*, NeurIPS 2026. This entry uses the PDF with SHA‑256 `4fd89be026cf6b9b5198f54558e125b220c79528c2b436d484e1508a7b50ed7d`. [Paper PDF](https://pdfs.potentialhedge.com/pdf/4fd89be026cf6b9b5198f54558e125b220c79528c2b436d484e1508a7b50ed7d.pdf) · [Author’s code](https://github.com/EricGilerson/MathLLM).

## What Lean checks

| Paper | Formalization |
| --- | --- |
| Eq. (1), unit-circle representation | [Circle](Lean/Circle.lean), `circle` and `circle_unit_norm` |
| Eq. (2), add and subtract via multiplication and conjugation | [Circle](Lean/Circle.lean), `circle_mod`, `circle_add` and `circle_sub` |
| Eq. (3), gated residual and output-head LoRA | [Interface](Lean/Interface.lean), `inject`, `gatedHead` and the inactive-path identities |
| §3.1, supported terminal equations and ordinary-path fallback | [Interface](Lean/Interface.lean), `extract`, `answer_exact` and `answer_invalid` |
| §3.2 and Appendix A, decimal coefficients, CRT and guarded arithmetic | [Arithmetic](Lean/Arithmetic.lean), `coefficientDot_exact`, `decimalDigits_exact`, `decode_encode` and `guardedCore_exact` |
| §3.2, exact division with singular lanes | [Arithmetic](Lean/Arithmetic.lean), `quotient_lt_good_product`, `partialQuotient_exact` and `repairDivision_exact` |
| §§4–5 and Appendix C, training losses, perplexity and metrics | [Interface](Lean/Interface.lean), `meanNll`, `mixedTargetLoss`, `headParameterCount`, `exactMatchRate` and `pairedSampleSD` |

For exact division `a = q*b`, the product of the discarded primes divides the positive divisor `b`. Because `a < P`, the quotient is strictly below the product of the retained primes. This is enough for partial CRT to recover the quotient and re-encode all missing lanes, including when a single prime remains. The guarded core theorem covers the four stated operations over the full bounded domain.

## PyTorch

[The frozen core](pytorch/core.py) builds the circle codebooks, modular lookup tables and CRT weights once. It uses floating-point codebook matching and integer residues and reconstruction. [The interface](pytorch/interface.py) takes explicit token IDs for the ten single-digit tokens, four operators, equals and optional whitespace. Operands have up to seven digit tokens. Other tokenizers can supply a token-level normalization. The parser conservatively rejects arithmetic continuations to the left of the candidate. A prompt-end boundary is required. Teacher-forced tensors may supply it explicitly.

The prepared route is reused at a mid-layer injection, a final injection and the output adapter. During cached decoding the caller can reuse that route and pass the global position offset. The frozen backbone or trainable backbone can be supplied as callables split at the two injection sites.

The [tests](tests/test_arb.py) check every residue pair for circle-based addition and subtraction, all 63 nonempty retained-lane masks, domain boundaries, fallback, gradient flow and a CUDA case. The real-valued Lean identities and the integer correctness proof apply to exact arithmetic. The PyTorch tests measure concrete floating-point executions. Published model accuracies, dataset runs and timings are empirical results from the paper.

Run these commands from the repository root.

```sh
lake --wfail build +Papers.ARB.Proofs
python -m pytest -q Papers/ARB/tests
```
