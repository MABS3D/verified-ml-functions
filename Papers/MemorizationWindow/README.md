# Train Smarter, Not Longer

Jingwei Zuo et al., *Train Smarter, Not Longer: Memorization-Guided Data Reuse for Efficient LLM Training*. [arXiv 2607.04969v1](https://arxiv.org/abs/2607.04969v1)

| Equation | Lean declarations in [Window.lean](Lean/Window.lean) |
| --- | --- |
| (1) | `retentionGap` subtracts the later loss from the first-exposure loss. |
| (2) | `sampleNLL` averages the negative conditional log probabilities over the tokens of the sample. |
| (3) | `memorized` requires the gap threshold throughout the given interval. `memorized_mono` proves that the criterion persists when restricting the horizon. |
| (4) | `retentionSet` and `retentionWindow` take the threshold-set supremum. `observedRetentionWindow` evaluates its finite-checkpoint counterpart. |
| (5) | `generalizationMaximum`, `selectGeneralizationWindow` and `selectGeneralizationWindow_spec` state the interval argmax and verify selection on a finite trace. |
| (6) | `effectiveWindow` takes the smaller of the two limits. |
| (7) | `safeReuse` encodes both epoch-length and epoch-count inequalities. |
| (8) | `epochMaximum` and `epochMaximum_spec` implement and verify the integer epoch argmax. |
| (9) | `rollbackGap` and `rollbackFromUnseen` compare a past sample against the unseen-token baseline at a fixed checkpoint. |
| (10) | `safeMixture` adds the strictly positive low-quality share. |

| Location | Unnumbered formulas and protocols |
| --- | --- |
| §3.3 | `corpusPosition`, `fixedOrderSpacing` and `shuffledExposureCount` give the exact within-order token lag and the total exposure count under shuffling. |
| §4.2 and Table 1 | `lowQualityFraction`, `cumulativeHighQuality`, `equivalentHighQualityEpochs` and `reportedEpochLengths` give the mixture fractions and the conversion between cumulative HQ tokens and epochs. |
| §5.3 | The same estimators apply separately to a trace from each source. |

Equations (3) and (4) agree on the endpoint when the threshold continues to hold up to that endpoint. A later recovery can extend the supremum after an earlier dip. The Lean implications use a bounded threshold set, and the finite-trace checks use the observed checkpoints. The safe-regime inequalities state the paper’s proposed criteria for reuse.

[PyTorch kernels](pytorch/window.py) implement masked sample NLL, rollback loss, threshold persistence, checkpoint selection and fixed-order spacing. [Tests](tests/test_window.py) exercise a trace with a threshold recrossing.
