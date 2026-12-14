# TensorLean: Formal Verification of Production GPU Kernels

[Paper v1](https://arxiv.org/abs/2612.05654v1) · [Lean](Lean/Equations.lean) · [PyTorch](pytorch/equations.py) · [Tests](tests/test_tensorlean.py)

| Source | Lean entry points | PyTorch entry points |
| --- | --- | --- |
| §§3–4, occurrence counts, happens-before, kernel ranks and contract composition | `arrives` `transfer` `wait` `waitGroup` `rankKernel` `rankNode` `noCycle` `compose` | `phases` `ranks` `check_trace` `obligations` |
| §§4–5, GEMM, rounding equations, tables, tile recurrences and online softmax | `gemm` `lane` `xorReduce` `rotate` `allclose` `roundBound` `mulBound` `fold` `closed` `online` `occurrence` | `four_lanes` `rotate` `allclose` `bound` `fold` `closed` `online` `occurrence` |

This models finite traces and operator-level expressions. It needs program and synchronization edges, input bounds and rounding hypotheses. A proof about these expressions does not certify a PTX binary, the scheduler, or a hardware implementation.

The [source index](math-index.csv) lists 1072 MathML occurrences in the [HTML version](https://arxiv.org/html/2612.05654v1), including repeated symbols, settings and inline notation. The digest hashes the HTML-decoded alt text with whitespace collapsed to single spaces. An occurrence count does not prove coverage. Theorems in the Lean file specify exactly which identities have proofs.
