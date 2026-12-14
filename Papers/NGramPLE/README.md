# Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings

[Paper v1](https://arxiv.org/abs/2612.13575v1) · [Lean](Lean/Equations.lean) · [PyTorch](pytorch/equations.py) · [Tests](tests/test_ngrample.py)

| Source | Lean entry points | PyTorch entry points |
| --- | --- | --- |
| §2, readout, key construction and shared layout | `key` `address` `packedOffset` `scaled` `mix` `site` `noContext` | `NGramPLE` `Readout` `prime_rows` |
| §§3–5 and appendix, Lion, comparisons, scaling and probes | `lion` `engram` `gateProbe` `writeRatio` `denseLoss` `equivalent` `liftRatio` | `TableLion` `lion_update` `engram_gate` `probe` `dense_loss` `equivalent` `lift_ratio` |

Use consistent units for the fitted active and total parameter counts. The normal CDF is a parameter in Lean. Padding restarts at each document run. Table placement on SSD and expert routing are outside this calculation.

The [source index](math-index.csv) lists 565 MathML occurrences in the [HTML version](https://arxiv.org/html/2612.13575v1), including repeated symbols, settings and inline notation. The digest hashes the HTML-decoded alt text with whitespace collapsed to single spaces. An occurrence count does not prove coverage. Theorems in the Lean file specify exactly which identities have proofs.
