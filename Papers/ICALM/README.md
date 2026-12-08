# I-CALM: Incentivizing Confidence-Aware Abstention for LLM Selective Answering

Haotian Zong et al. [arXiv:2604.03904v2](https://arxiv.org/abs/2604.03904v2)

[Lean metrics](Lean/Metrics.lean) · [Lean certification](Lean/Certification.lean) · [PyTorch kernels](pytorch/icalm.py) · [Tests](tests/test_icalm.py)

I-CALM evaluates the answer displayed in the first stage and elicits a forced candidate if the first stage abstains. The deployment extension learns an uncertainty cutoff on a held-out calibration sample.

## Numbered equations

| Paper | Lean declaration and meaning |
| --- | --- |
| (1) | `pointBrier` gives the squared error for one candidate and `brier` averages it. |
| (2) | `empiricalECE` weights the absolute confidence–accuracy gap by each bin's mass. |
| (3) | `acceptedSampleCount`, `acceptedErrorCount` and `accepted_counts_eq_sums` give the finite threshold counts and their indicator-sum forms. |
| (4) | `betaQuantile`, `cpUpper`, `bonferroniLevel` and `bonferroniUCB` state the one-sided Clopper–Pearson bound, including the all-error endpoint. |
| (5) | `binomialAtom`, `binomialLowerTail` and `binomialPValue` give the exact one-sided test and the empty-sample convention. |
| (6) | `multistartUCB` and `cpUpper_all_errors` give the all-error upper bound of one. |
| (7) | `multistartUCB` divides the error budget by the number of starts and calls `cpUpper` for the beta-quantile branch. |

## Unnumbered formulas and protocols

| Paper | Lean declaration and meaning |
| --- | --- |
| §2.1 and Appendix E.3 | `realizedOutcome` and `totalReward` apply the announced payoff. `expectedAnswerPayoff`, `utilityThreshold` and `payoff_scale_comparison` give its expected-value decision rule and positive rescaling identity. |
| §2.2 | `eventualCandidate`, `eventualCorrect`, `firstStageCoverage`, `farAnswered`, `farOverall`, `errorCapture` and `correctRetention` give the two-stage evaluation. `abstentionInformedness`, `informedness_eq_abstention_gap` and `informedness_bounds` give both expressions for Youden's J and its range. |
| §3 and Appendix D | `matchedCoverageBaseline` takes the top-ranked candidates at the first-stage answer count. |
| Appendix B and C.1 | `popQAMatch`, `populationCalibrationGap`, `inEqualWidthBin`, `calibrationBin`, `reportedBins` and `confidenceCorrelation` give the free-response evaluator and confidence diagnostics. `geometricAnswerProbability`, `answerKeyProbability`, `plurality` and `medianConfidence` give the answer-token and sampled multiple-choice aggregations. The same calibration kernels take either `surfacedItems` or the full evaluation set. |
| Appendix E.3 and E.5 | `reportedPayoffScales`, `announcedAbstainRewards` and `popularityTerciles` give the sweep values and rank-based rare/common cohorts. |
| Appendix E.7 | `uncertainty`, `uncertainty_acceptance`, `populationFAR`, `empiricalCFAR`, `empiricalCFAR_at_one`, `acceptedAt_mono`, `publishedUncertaintyGrid` and `publishedFailureBudget` give the population and empirical quantities. `mostPermissive_spec`, `bonferroniFromCalibration`, `certifiedPath`, `certifiedByAnyStart`, `multistartFromCalibration` and `deploymentAccepts` give both algorithms and the reject-all case. |
| Appendix E.7 propositions | `bonferroni_success_mass` proves the simultaneous band from the fixed-cutoff coverage premise. `path_failure_mass` and `multistart_success_mass` give the first-true-null argument and the union over starts from fixed-null p-value validity. `binomial_pvalue_mass_at_boundary` verifies the finite exact test at the null boundary. `bonferroni_selection_safe` and `multistart_selection_safe` transfer these events to the threshold picked for deployment. |

For a target of one and all accepted candidates wrong, including an empty accepted sample, the upper bound equals one and passes the upper-bound comparison. The binomial p-value equals one and fails at a test level below one. Lean proves this endpoint in `tests_at_target_one`. PyTorch follows Algorithm 1's upper-bound rule for Bonferroni and Algorithm 2's p-value rule for the multistart scan.

The fixed-cutoff Clopper–Pearson coverage and composite-null p-value validity for random calibration samples are explicit premises of the measure-level results. The fixed-sequence proof allows arbitrary risk order across the grid. PyTorch evaluates the finite binomial tail on the log scale and inverts it by float64 bisection. The coverage-matched baseline uses the input order for equal confidence scores.
