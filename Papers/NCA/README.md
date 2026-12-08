# Training Language Models via Neural Cellular Automata

Dan Lee, Seungwook Han, Akarsh Kumar and Pulkit Agrawal. The equation references follow the OpenReview PDF with SHA-256 `f8220cf1f1a8e13ca94ee942a341e0a27d6bb623269222f6c85a8df77200eeb2`. [OpenReview](https://openreview.net/pdf?id=3ryTlHkGEr) · [arXiv 2603.10055v2](https://arxiv.org/abs/2603.10055v2)

## Formula coverage

The page numbers refer to the OpenReview PDF. [Automata.lean](Lean/Automata.lean) contains the generator and [Metrics.lean](Lean/Metrics.lean) contains the learning objective and diagnostics.

| PDF location | Formula | Lean definition or proof |
| --- | --- | --- |
| §3.1, p. 4 | Toroidal 3×3 neighborhoods, one-hot convolution, ReLU MLP and categorical softmax with `τ = 0.001` | `offset`, `neighborhood`, `convFeatures_eq_lookup`, `logits`, `cellProbability`, `paperTemperature`, `PaperGrid` and `PaperRule` |
| §3.1 and Algorithm 1, pp. 4, 18 | Independent uniform start and the synchronous trajectory from state 0 to state T with a fixed rule | `initialProbability`, `initialProbability_sum`, `gridProbability_sum`, `trajectoryProbability`, `nextGrid`, `stateAt` and `rollout_length` |
| §3.1 and Algorithm 1, pp. 4, 18 | Compressed bytes over raw bytes, conversion to percent, and strict acceptance above 50% | `compressionRatio`, `compressionPercent`, `paperCompressionThreshold`, `firstAccepted_iff` and `sampleComplexNCA` |
| Algorithm 1, p. 18 | Range of the ratio when the compressed bytes are nonempty and no longer than the input | `compressionRatio_mem` and `compressionRatio_gt_one` |
| §3.1 and Algorithm 1, pp. 4, 18 | Patch count HW/p², little-endian sum, and n^(p²) distinct patches | `patchCount_eq`, `patchCode_eq_sum`, `patchVocabulary_bijective`, `paperGridTokens_length` and `paperPatchVocabulary` |
| §3.1 and Algorithm 1, pp. 4, 18 | Unframed patch stream, grid delimiters and the 2048-token cap | `tokenize_length`, `frameGrid`, `framedTokens_length` and `paperContextLimit` |
| §3.2, p. 4 | Sum of negative conditional log probabilities over all prefix-token pairs | `causalLoss`, `causalLogitLoss` and `causalLoss_softmax` |
| §§4.2 and 4.5, p. 5 | 20× token budget, validation perplexity and convergence speed including the pre-pre-training tokens | `computeOptimalBudget`, `validationPerplexity`, `tokensToPerplexity`, `convergenceSpeedToFinal` and `convergenceSpeed_scratch` |
| Figures 3 and 4, pp. 7–8 | Percentage change and percentage reduction in validation perplexity | `perplexityChangePercent` and `perplexityImprovementPercent` |
| §5.3.2 and Appendix B, pp. 8–9, 18–19 | Relative token frequencies, the gzip bands and the three alphabet sizes | `relativeFrequency`, `reportedFiniteCompressionBands`, `paperMinimumRatio` and `reportedAlphabetSizes` |
| Appendix C and Table 1, pp. 19–20 | 10% warmup and cosine learning-rate schedule | `paperWarmupSteps` and `cosineWarmup` |
| §4.5 and Appendix D, pp. 5, 20 | Pass@k estimator and mean, chance-normalized BigBench score, task cutoff and decoding sweep | `passAtK`, `passAtK_mem`, `meanPassAtK`, `bigBenchTaskScore`, `bigBenchTaskEligible`, `reportedGsm8kHumanEvalK`, `reportedBigBenchK`, `reportedDecodesPerRun`, `decodingTemperatureSweep`, `bestDecodingTemperature_spec` and `reportedTopP` |
| Appendix E and Tables 2–3, pp. 20–21 | Seed standard deviation, one-tailed Welch test and p < 0.05 reporting threshold | `sampleStd`, `oneStdBand`, `welch`, `studentDensity`, `welchUpperPValue`, `welchPerplexityPValue`, `reportedScorePValue` and `paperSignificant` |
| Appendix F, p. 21 | Expected distance as a sum over offsets d from query t with softmax over scores qᵀk_{t−d} | `keyAtDistance`, `attentionDistanceFromOffsets` and `attentionDistanceFromQK_eq_offsets` |
| Figure 10, p. 22 | Sum over causal keys j ≤ i of (i − j) times the head-averaged attention weight | `headMeanPattern`, `expectedAttentionDistance` and `headMeanAttentionDistance_eq` |
| Appendix G and Table 4, p. 22 | Pass@k means and standard deviations and the absolute-scale percentage-point gain Δ | `meanPassAtK`, `sampleStd` and `percentagePointGain` |
| Appendix H, p. 23 | Repeated and control inputs, +1 key, and paired score averaged over N samples and the eligible query set | `controlledInputs_lengths`, `inductionTarget_formula`, `inductionTarget_first_half`, `prefixMatchingScoreOn` and `prefixMatchingScore_full` |
| Figure 5 and Appendix H, pp. 8, 23 | Pooled null over all random-model heads, strict 99th-percentile cutoff, and experimental repeat lengths and counts | `pooledNullScores`, `aboveNullModelHeads`, `probeRepeatLengths`, `probeSampleCount` and `probeModelsPerGroup` |
| Appendix I, pp. 23–24 | Per-sequence vocabulary remapping with at most 2048 distinct IDs | `remapTokenIds`, `remapVocabulary_limit` and `remapTokenIds_belowContext` |
| Appendix J, p. 24 | WQ WKᵀ and WV Wprojᵀ against their positive and negative diagonal-shift targets, with the coefficient sweep | `mimeticQK`, `mimeticVO`, `projectionProduct_eq_target_add_residual`, `mimeticApproximation` and `mimeticScales` |

Lean uses zero-based query and key indices. The offset sum ranges over valid causal keys. The induction probe admits any subset of the second-half queries whose +1 key lies in the first half. Its default uses all `L - 1` such queries. The empirical percentile uses linear interpolation, and the per-sequence relabeling orders IDs by first occurrence.

The convergence calculation uses the first recorded checkpoint at or below the target perplexity. The warmup count rounds down to a whole step, and the cosine schedule uses a zero final rate. Appendix J's approximation accepts the noise matrices and the two Frobenius tolerances as inputs. The gzip filter accepts the serializer, compressor and trial draws as inputs. Figures and tables provide empirical inputs and measurements.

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
