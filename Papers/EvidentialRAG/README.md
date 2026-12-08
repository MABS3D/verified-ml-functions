# EvidentialRAG: Quantifying and Mitigating Information Conflict in Multi-Source Retrieval-Augmented Generation via Evidential Deep Learning

[Versioned source](https://arxiv.org/abs/2607.10491v1) · [Equation anchors](https://arxiv.org/html/2607.10491v1)

[Lean Fusion](Lean/Fusion.lean) · [PyTorch](pytorch/evidential_rag.py) · [Tests](tests/test_evidential_rag.py)

The catalog pins the attached PDF checksum. The 28 displayed groups below use the versioned HTML anchors, including unnumbered displays and appendices.

## Equations

| Source anchors | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| S3.E1–6 | Claim frame, concentration, predictive law and normalized mass | `frame`, `concentration`, `strength`, `predictive`, `evidenceMass`, `evidence_normalized` | `align_claim_evidence`, `concentrations`, `evidence_mass` |
| S3.E7–11 | Conflict, agreeing support, ignorance transfer and renormalization | `conflict`, `alignedSupport`, `jointIgnorance`, `fusePair`, `fusePair_normalized` | `conflict`, `fuse_pair` |
| S3.E12–15 | Iterative fusion, pairwise diagnostic and route | `combine`, `globalUncertainty`, `averageConflict`, `route`, `threshold_routes`, `reportedPolicy` | `evidential_route`, `route` |
| S4.E16–20 | Exact match, token F1, ROUGE-L and BERTScore | `exactMatch`, `precisionRecall`, `harmonic`, `rougeL`, `bertPrecision`, `bertRecall` | `exact_match`, `token_f1`, `rouge_l`, `bert_score` |
| S4.E21–25 | Hallucination, conflict resolution and refusal | `hallucinationRate`, `conflictResolutionRate`, `refusalScores`, `harmonic` | `annotated_rates`, `refusal_metrics` |
| S4.E26–28 | Calibration, confidence and relative latency | `expectedCalibrationError`, `singletonConfidence`, `relativeCost`, `callCount`, `cohenKappa` | `calibration_error`, `relative_cost`, `cohen_kappa` |

## Implementation details

The fusion follows the paper’s reranker order and reports the unfused conflict separately. Normalization of the pairwise rule is proved for positive agreeing support. The printed zero-support branch is preserved. The retrieval pipeline obtains positive ignorance from finite evidence concentrations.

## Inline formulas and appendix calculations

| Source | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| §3.4 | Conjunctive mass partition and ignorance after conflict transfer | `conflict_decomposition`, `conjunctive_mass_partition`, `transfer_in_unit_interval` | `conjunctive_masses`, `fuse_pair` |
| §5.8 and Table 11 | Logical decisions and physical model passes | `batchedRAGCallCount`, `relativeCost` | `batched_call_count`, `relative_cost` |
| §4, Tables 4–7 and 13 | Matched bootstrap, annotation agreement and evidence-score correlation | `pairedDifference`, `bootstrapMeanDifference`, `cohenKappa`, `agreementCorrelation` | `paired_bootstrap_difference`, `cohen_kappa`, `agreement_correlation` |

For five retrieved chunks the cost accounting yields six logical decisions and two physical passes. The matched bootstrap takes paired metric rows and returns their mean difference and percentile interval.

Appendix A fixes the default transfer, routing thresholds, and bin count. Appendix B supplies the claim schema. The implementation accepts aligned evidence or caller-supplied claim canonicalization and supports the set or multiset interpretation of token overlap.
