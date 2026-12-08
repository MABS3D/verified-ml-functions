# MARVEL: Modular Abstention for Reliable and Versatile Expert LLMs

[OpenReview submission](https://openreview.net/pdf?id=cVb6jJilvJ) · [Lean declarations](Lean/MARVEL.lean) · [PyTorch kernels](pytorch/marvel.py) · [Tests](tests/test_marvel.py)

The source is the attached, line-numbered 17-page ICLR 2026 submission. The catalog pins its SHA-256. The display equations on pages 3–4 are unnumbered, so this guide uses the manuscript line numbers.

| PDF lines | Lean declaration and meaning |
| --- | --- |
| 136–137 | `taskDataset` keeps the task instruction–response records. |
| 140–142 | `abstentionDataset` assigns the category-specific refusal target. |
| 145–148 | `loraExpert` adds the low-rank product to the frozen weight. The matrix types enforce the input, output and rank dimensions. |
| 149–152 | `loraForward` computes the factored forward. `loraForward_eq` proves equality with the dense operation. |
| 154–155 | `combinedBank` represents the disjoint task and abstention expert banks. |
| 162–167 | `routerDataset` chooses between an answer target and a refusal target from correctness on the frozen expert's validation split. |
| 169–172 | `printedForward` represents the printed sum with caller-supplied task/abstention indices for every retained coefficient. `harmonizedForward` is the per-expert bank interpretation used by the sparse kernel. `zero_routing_keeps_base` verifies the frozen base contribution. |
| 173–174 | `routerLogits`, `routerWeights`, `topK` and `topK_length` give the shaped router matrix, probabilities and selected entries. |

The printed harmonization uses a sum indexed by expert coefficient and leaves the task and abstention indices unbound. PyTorch exposes both a sparse disjoint-bank operation and a dense operation with an explicit pairing. It masks the full softmax without renormalizing after top-k and breaks equal-logit ties by index order. LoRA uses the unscaled product as printed by default and supports explicit alpha/rank scaling through `loraScale`, with `loraRank` and `loraAlpha` giving the reported configuration.

| Other formula or protocol | Lean declaration and meaning |
| --- | --- |
| §3 and Appendix A.2 | `effectiveReliability`, `reliableAccuracy`, `abstentionAccuracy`, `abstentionRate` and `overAbstentionRate` implement the evaluation scores. Abstention accuracy takes the appropriate-refusal labels described by the cited metric. [Feng et al.](https://aclanthology.org/2024.emnlp-main.239/) |
| §5, Fig. 2 and Appendix A.4 | `meanRoutingWeight` gives the token/layer average; `meanCategoryAbstention` gives the category macro average. |
| Appendix A.3 | `effectiveBatch` multiplies the per-device batch size, accumulation count and device count. The sparse PyTorch forward permits gradients to the gate and keeps the base and the two LoRA factors frozen. |

The kernels take precomputed token targets and factor weights. They can be used without the original datasets or an LLM checkpoint.
