# Training Language Models via Neural Cellular Automata

Dan Lee, Seungwook Han, Akarsh Kumar and Pulkit Agrawal. The equation references follow the OpenReview PDF with SHA-256 `f8220cf1f1a8e13ca94ee942a341e0a27d6bb623269222f6c85a8df77200eeb2`. [OpenReview](https://openreview.net/pdf?id=3ryTlHkGEr) · [arXiv 2603.10055v2](https://arxiv.org/abs/2603.10055v2)

## Formula coverage

| Paper location | Lean definition or proof |
| --- | --- |
| §3.1, toroidal update and temperature softmax | [Automata.lean](Lean/Automata.lean) defines `offset`, `neighborhood`, `convFeatures`, `logits` and `cellProbability`. It proves the one-hot convolution identity and normalizes both the categorical and joint grid laws. |
| §3.1 and Appendix A, initialization and recurrent trajectory | `initialProbability` encodes the product of uniform cell laws. `nextGrid`, `stateAt` and `rollout` use the same fixed rule for the `T + 1` states. |
| §3.1, compression percentage and framed sequence | `compressionPercent` gives the percentage of compressed bytes. `framedTokens` adds the start and end IDs and caps the combined sequence at 2048 tokens by default. |
| Algorithm 1, patch count and base-`n` token | `patchCount_eq`, `patchCode_eq_sum`, `patchVocabulary_bijective` and `tokenize_length` verify tiling, the little-endian sum, the full vocabulary bijection and the unframed sequence length. |
| Algorithm 1, gzip filter | `compressionRatio`, `firstAccepted` and `sampleComplexNCA` use the unframed stream and a strict threshold. Lean takes trial draws and the serialization and compression functions as inputs. |
| §3.2, autoregressive cross-entropy | [Metrics.lean](Lean/Metrics.lean) defines `causalLoss` on prefixes and proves its equality to `causalLogitLoss` after applying softmax. |
| §§4.2 and 4.5, token budget and transfer | `computeOptimalBudget`, `validationPerplexity` and `convergenceSpeed` express the 20× budget, perplexity and total-token speed ratio. |
| §4.5 and Appendix G, reasoning scores | `passAtK` gives the cited estimator and its `[0, 1]` bound. `normalizedChoiceScore` includes the stated chance correction, with the clamp used by the authors' evaluator. |
| Appendices B and C | `relativeFrequency` and `cosineWarmup` express the normalized token histogram and warmup schedule. The schedule uses a zero final rate. |
| Appendix E, statistical significance | `sampleVariance`, `welch`, `studentDensity` and `welchUpperPValue` define the one-sided test from the sample statistics to the Student-t tail integral. |
| Appendix F, expected attention distance | `attentionDistanceFromQK` uses the masked dot-product softmax. `expectedAttentionDistance` gives the distance-weighted sum and `headMeanAttentionDistance` averages across heads as in Figure 10. |
| Appendix H, induction probe | `controlledInputs`, `inductionQuery`, `inductionTarget`, `prefixMatchingScore` and `aboveNullHeads` express the paired probe, the +1 key and the 99th-percentile threshold. |
| Appendix I, token relabeling | `remapTokenIds` assigns a compact vocabulary separately to each input. |
| Appendix J, mimetic initialization | `mimeticQK` and `mimeticVO` give the target products with positive and negative diagonal shifts. The diagonal identities are proved. |

The induction probe uses queries from the second half whose +1 key lies in the first half, so each pair has `L - 1` eligible queries. The empirical percentile uses linear interpolation, and the per-sequence relabeling orders IDs by first occurrence.

## PyTorch

[automata.py](pytorch/automata.py) implements the synchronous `12 × 12`, ten-state generator with spatial circular padding, four convolution channels and a 16-unit hidden layer. Its default temperature is the PDF's `τ = 0.001`. The authors' public training command sets `0.0001`. Its reference initialization uses fan-in-scaled truncated-normal weights and zero biases. Gzip scoring defaults to level 9 on unframed little-endian int32 patch IDs. Short streams can have ratios above one from gzip overhead. [Author generator](https://github.com/danihyunlee/nca-pre-pretraining/blob/bdd1c71e04eb2e5a2c91481faf278e95846b4431/utils/nca.py) · [Author training command](https://github.com/danihyunlee/nca-pre-pretraining/blob/bdd1c71e04eb2e5a2c91481faf278e95846b4431/scripts/prepretraining/nca_prepretraining.sh)

[metrics.py](pytorch/metrics.py) implements the numerical metrics. The input logits to `sequence_nll` must be aligned with the next tokens. For logits emitted after each token, call it with `logits[..., :-1, :]` and `tokens[..., 1:]`. `welch_upper_pvalue` uses SciPy for the Student-t CDF. All other calculations use PyTorch and the Python standard library. The BigBench score is applied per task after averaging item-level results. [Author evaluator](https://github.com/danihyunlee/nca-pre-pretraining/blob/bdd1c71e04eb2e5a2c91481faf278e95846b4431/src/eval/bigbench.py)

```python
import torch

from Papers.NCA.pytorch.automata import sample_complex_nca, tokenize_trajectory

rng = torch.Generator().manual_seed(7)
sample = sample_complex_nca(steps=12, minimum_ratio=0., max_attempts=1, generator=rng)
assert sample is not None
training_ids = tokenize_trajectory(sample.trajectory)
```

`sample_complex_nca` returns the first accepted rollout or `None` if its retry budget runs out. Pass `max_attempts=None` to repeat until acceptance.

Run the checks from the repository root.

```sh
lake --wfail build +Papers.NCA.Proofs
python -m pytest -q Papers/NCA/tests
```
