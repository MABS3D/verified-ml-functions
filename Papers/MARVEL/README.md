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
| 169–172 | `printedForward` represents the printed sum with caller-supplied task/abstention indices for every retained coefficient. `harmonizedForward` describes the per-expert sum. `routedLoRAForward` composes it with the factored bank and router; `routedLoRAForward_zero_k` verifies the frozen base contribution. |
| 173–174 | `routerLogits`, `routerWeights`, `topK` and `topK_length` give the shaped router matrix, masked probabilities and selected entries. |

The printed harmonization uses a sum indexed by expert coefficient and leaves the task and abstention indices unbound. PyTorch exposes both a sparse disjoint-bank operation and a dense operation with an explicit pairing. It masks the full softmax without renormalizing after top-k and breaks equal-logit ties by index order. LoRA uses the unscaled product as printed by default and supports explicit alpha/rank scaling through `loraScale`, with `loraRank` and `loraAlpha` giving the reported configuration.

| Other formula or protocol | Lean declaration and meaning |
| --- | --- |
| §3 | `mergeTrainingData`, `fixedWeightMerge` and `calibrationRidgeObjective` give the concatenation, fixed expert combination and regularized calibration objective described for the merging baselines. `expertSampleCounts` and `routingSampleCount` record the reported sample budgets. |
| §3 and Appendix A.2 | `effectiveReliability`, `reliableAccuracy`, `abstentionAccuracy`, `abstentionRate` and `overAbstentionRate` implement the evaluation scores. Abstention accuracy takes the appropriate-refusal labels described by the cited metric. [Feng et al.](https://aclanthology.org/2024.emnlp-main.239/) |
| §5, Fig. 2 and Appendix A.4 | `meanRoutingWeight` gives the token/layer average; `meanCategoryAbstention` gives the category macro average. |
| Appendix A.3 | `effectiveBatch` multiplies the per-device batch, accumulation count and device count. `expertMaximumTokens`, `expertSchedule`, `expertBatch`, `routerBatch`, `routerLearningRate` and `routerEpochs` record the training configuration. |
| Lines 175–178 and Appendix A.3 | `tokenNll`, `tokenNll_eq_neg_log_softmax`, `causalTokenNll` and `shiftedTokenNll` encode standard causal supervised fine-tuning with masked next-token targets. The manuscript describes the role of the router loss and leaves its explicit formula open. |

## Numerical kernels

| PDF lines | PyTorch operation |
| --- | --- |
| 136–137 | `task_examples` pairs each instruction with its task response. |
| 140–142 | `abstention_examples` copies the category target across its instructions. |
| 145–148 | `ExpertLoRALinear` holds the pretrained weight fixed and exposes the two factors for optimization. |
| 149–152 | `lora_linear` applies the base and unmerged low-rank product. |
| 154–155 | `combine_expert_banks` concatenates the two factor banks in router-index order. |
| 162–167 | `route_examples` and `router_targets` choose answer or refusal targets using the frozen expert's validation correctness. |
| 169–172 | `paired_forward` evaluates the printed operation for a supplied pairing. `routed_lora` and `RoutedLoRALinear` apply the sparse per-expert interpretation. |
| 173–174 | `topk_probabilities` and `routed_lora` evaluate the gate and retained full-softmax coefficients. |

`causal_token_nll` trains the experts and router on the shifted answer or refusal targets. To train an expert, optimize the parameters exposed by `ExpertLoRALinear`. To train the second stage, pass the trained experts to `RoutedLoRALinear` and optimize its gate. The tests take an optimizer step in both stages and check the resulting parameter changes. [Training example](tests/test_marvel.py)

`merge_training_data`, `fixed_weight_merge`, `calibration_ridge_objective` and `calibration_ridge_weights` provide the baseline calculations as described in §3. `model_capability_metrics`, `query_refusal_rates`, `mean_routing_weights`, `mean_category_abstention` and `effective_batch` cover evaluation and effective batch sizes. The reported LoRA and training values are available as `EXPERT_RANK`, `EXPERT_ALPHA`, `EXPERT_SAMPLE_COUNTS`, `EXPERT_MAXIMUM_TOKENS`, `EXPERT_SCHEDULE`, `EXPERT_BATCH`, `ROUTING_SAMPLE_COUNT`, `ROUTER_BATCH`, `ROUTER_EPOCHS` and `ROUTER_LEARNING_RATE`.
