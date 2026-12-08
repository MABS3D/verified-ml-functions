# Data Repetition Beats Data Scaling in Long-CoT SFT

Dawid J. Kopiczko, Sagar Vaze, Tijmen Blankevoort and Yuki M. Asano, *Data Repetition Beats Data Scaling in Long-CoT Supervised Fine-Tuning*. [arXiv 2602.11149v2](https://arxiv.org/abs/2602.11149v2)

| Equation | Lean declarations in [LongCoT.lean](Lean/LongCoT.lean) |
| --- | --- |
| (1) | `responseNLL`, `responseCrossEntropy` and `responseCrossEntropy_eq_nll` give the summed response-only objective and verify its form from softmax logits. |

| Location | Unnumbered formulas and protocols |
| --- | --- |
| §2.1, Figure 2 and Table 1 | `updateBudget`, `equalBudget_examples`, `trainingGrid` and `trainingGrid_count` give the batch-size-one product, equal-budget examples and its triangular grid. `nestedTrainingSplits` proves the prefix property of the nested sample sizes. |
| §§2.2–3 | `accuracyAt`, `passAt`, `terminationRate`, `evaluationAttempts`, `generationBudget`, `equalBenchmarkMean` and `scoreChange` give the evaluation statistics. `accuracyAt_le_passAt` proves their ordering on the same generations. |
| §4 | `scoredTokenAccuracy`, `firstAccuracyCrossing` and `memorizationCondition` implement a supplied threshold on training token accuracy. `nextTokenEntropy` and `validationEntropy` give the token-level Shannon entropy and its average. |
| Appendices A–B | `warmupSteps`, `learningRate` and `reportedSampling` give the cosine schedule with warmup and the two sampling specifications. |
| Appendix C | `gpqaTable5Total_eq` checks the generation denominator. `terminatedAccuracy`, `terminatedWrongCount` and `jointAccuracy_eq_termination_mul_conditional` give and connect the table's conditional and unconditional quantities. |
| Appendices D–E | `meanResponseLoss`, `accuracyAt`, `passAt` and `terminationRate` are the calculations underlying the displayed loss traces and evaluation tables. |

The stopping rule takes an explicit token-accuracy threshold. Appendix C conditions on EOS and uses the joint count of correct terminated attempts. It equals the unconditional correct count in a setting where every correct attempt terminates.

[PyTorch kernels](pytorch/long_cot.py) provide the masked objective, generation metrics, token accuracy and entropy. [Tests](tests/test_long_cot.py) check the fixed-budget grid and the different evaluation denominators.
