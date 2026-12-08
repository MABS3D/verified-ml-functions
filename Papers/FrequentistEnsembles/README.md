# Deep Ensembles for Epistemic Uncertainty: A Frequentist Perspective

[Versioned source](https://arxiv.org/abs/2510.22063v4) · [Equation anchors](https://arxiv.org/html/2510.22063v4)

[Lean Ensembles](Lean/Ensembles.lean) · [PyTorch](pytorch/ensembles.py) · [Tests](tests/test_ensembles.py)

The catalog pins the attached PDF checksum. The 56 displayed groups below use the versioned HTML anchors, including unnumbered displays and appendices.

## Equations

| Source anchors | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| S2.E1, S3.Ex1–2, A1.Ex9–11, A1.Ex18–19, A1.Ex48 | Posterior and bootstrap information | `posteriorInformation`, `bootstrapInformation`, `mutualInformation` | `deep_ensemble`, `nested_bootstrap` |
| S3.E2, S3.Ex3–4, A1.Ex16–17 | Fisher prediction variance and leading coefficient | `predictedVariance`, `leadingTerm`, `binaryLeading`, `binary_leading_identity` | `asymptotic_information`, `laplace_information` |
| S3.Ex5–6, A1.Ex47, A1.Ex52–55 | Bootstrap consistency, centering and the leading ratio | `scaledParameter`, `boundedLipschitzDistance`, `convergesInProbability`, `scaledRemainder`, `same_leading_ratio` | `bootstrap_weights`, `bootstrap_predictions`, `deep_ensemble` |
| S3.Ex7–8, S3.E3–4 | Data/seed identity and fixed-data deep ensemble | `nestedInformation`, `resamplingInformation`, `seedInformation`, `nested_decomposition`, `fixedDatasetEnsemble` | `nested_bootstrap`, `deep_ensemble`, `compare_estimators` |
| A1.Ex12–15 | Score, uniform tests and moment control | `fisherScore`, `uniformlyConsistentTests`, `momentControl` | `asymptotic_information`, `bootstrap_weights` |
| A1.Ex20–32, A1.Ex34–35, A1.Ex37–38, A1.Ex49–50 | Entropy derivatives, Taylor terms and cancellation | `entropyGradient`, `entropyHessian`, `entropyThird`, `linearTaylor`, `quadraticTaylor`, `cubicRemainder`, `mean_linear_taylor_zero`, `posteriorQuadratic`, `finite_taylor_information` | `entropy_derivatives`, `entropy_taylor`, `empirical_second_order` |
| A1.Ex40–46, A1.E5 | Convergence and scaled remainder | `scaledParameter`, `boundedLipschitzDistance`, `momentControl`, `convergesInProbability`, `scaledRemainder`, `leadingTerm` | `asymptotic_information`, `empirical_second_order` |

## Implementation details

Appendix A states regularity and moment hypotheses for the estimator, posterior, and bootstrap limits. The entropy manipulation and ratio step are formalized. The ratio uses a nonzero common leading coefficient. The Gaussian limit and validity of the bootstrap under the paper’s regularity conditions are model premises, with the centering parameter, bounded-Lipschitz distance and convergence in probability made explicit.

Appendix B and §6 use `originSlope`, `rankCorrelation`, `normalizedExponentialWeights`, `influenceApproximation` and `laplacePrecision`. The PyTorch estimator takes either resampling weights and predictions from a supplied fitting callback or an already fitted covariance.

## Inline formulas and appendix calculations

| Source | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| §1 and Algorithm 1 | Binary logistic law, Dirichlet normalization and weighted likelihood | `binaryLogistic`, `dirichletWeight`, `dirichlet_weight_sum`, `weightedLogLikelihood`, `maximizesWeightedLikelihood` | `binary_logistic`, `bootstrap_weights`, `weighted_log_likelihood`, `bootstrap_predictions` |
| Appendix A.2 | Centered score, Fisher outer product and scaled estimation residual | `fisherScore`, `meanScore`, `centeredScore`, `scoreFisher`, `scoreResidual`, `convergesInProbability` | `empirical_score_fisher`, `asymptotic_information` |
| Appendix B.2 | Empirical Hessian and parameter influence | `empiricalLogLikelihoodHessian`, `influenceFunction`, `influenceApproximation` | `influence_functions`, `influence_parameters` |

The paper uses unit-sum bootstrap weights in the score equations and mean-one weights in the parameter perturbation. Positive rescaling preserves the weighted maximum-likelihood objective's optimizer. The influence routine accepts the selected parameter vector, with any frozen layers held in the callable.
