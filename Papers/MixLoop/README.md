# MixLoop: Mixed-Depth Serving of Looped Language Models via Model-System Co-Design

[Paper 2612.15467v1](https://arxiv.org/abs/2612.15467v1) · [Lean](Lean/Equations.lean) · [PyTorch](pytorch/equations.py) · [Tests](tests/test_mixloop.py)

| Source | Lean entry points | PyTorch entry points |
| --- | --- | --- |
| §§2–3, Eqs. 1–4, 8.1–8.3 | `recur` `delta` `merged` `hrmDepth` `pages` `risk` `dim` | `DepthLinear` `schedule` `token_risk` |
| Eqs. 5–6 and 8.4–8.15 | `tangent` `pinv` `truncated` `tailSq` `errorSq` `distanceBound` `factorScale` | `tangent` `truncated_solution` `certificate` |
| Eqs. 7–9 and 8.16–8.31 | `grad` `hessian` `beta` `descent` `margin` `benefit` `riskBound` | `ce_geometry` `certificate` |
| Eqs. 8.32–8.35 | `tokenMean` `eventProb` `cover` `hoeffding` `threshold` `deviation` | `token_risk` `deviation` |
| Appendix 8, derivative, regret and concentration calculations | `ceRemainder` `remainderBound` `chainGradient` `gradDifference` `finiteDeviation` | `ce_remainder` `pullback` `site_stats` `token_measure` `concentration` |
| Appendix 8, finite-sample certificate checks | `empirical` `nearOptimal` `admissible` `adjoint` | `risk_checks` `ratio_difference` |
| Appendix 8, projection geometry and sufficient conditions | `smooth` `remainder` `m1` `errorSq` `benefit` `maxBenefit` | `geometry` `comparator` `risk_slack` |

Depth and call count are distinct. Give each stack its own depth-to-call-count map, with zero-based calls. The simulated scheduler counts reservations in an admitted batch. It does not allocate GPU pages. For the finite-dimensional specialization, represent the hidden-space norm with square-root mass weights. The SVD, derivatives and smoothness estimates are inputs to Lean identities, not certified estimates for a trained model. Strict population improvement is conditional on the supplied bounds, feasibility and the assumptions in the paper.

The [source index](math-index.csv) records 872 MathML occurrences in the [versioned HTML](https://arxiv.org/html/2612.15467v1). SHA-256 covers HTML-decoded alt text with whitespace collapsed. Inline symbols, repetitions and settings count as occurrences. This inventory is independent of the implemented calculations above. Only the statements marked as theorems have Lean proofs.

## Equation lookup

Each group links to its first occurrence in the source index. The labels follow the HTML identifiers, including unnumbered displays (Ex) and split lines. Links in the last two columns locate the relevant calculation, including hypotheses or bound terms when the paper gives a derivation.

| Group | Calculation | Lean | PyTorch |
| --- | --- | --- | --- |
| [S2.E1](math-index.csv#L11) | Shared recurrence | [recur](Lean/Equations.lean#L10) | [recurrent](pytorch/equations.py#L44) |
| [S2.E2](math-index.csv#L16) | Effective projection | [merged](Lean/Equations.lean#L14) | [merged](pytorch/equations.py#L39) |
| [S3.E3](math-index.csv#L42) | Call-specific residual | [delta](Lean/Equations.lean#L12) | [forward](pytorch/equations.py#L35) |
| [S3.E4](math-index.csv#L48) | Token CE | [risk](Lean/Equations.lean#L22) | [token_risk](pytorch/equations.py#L59) |
| [S4.E5](math-index.csv#L119) | Spectral tail error | [errorSq](Lean/Equations.lean#L49) | [truncated_solution](pytorch/equations.py#L75) |
| [S4.E6](math-index.csv#L130) | Distance bound | [distanceBound](Lean/Equations.lean#L50) | [certificate](pytorch/equations.py#L111) |
| [S4.E7](math-index.csv#L140) | Conditional CE with fixed head | [risk](Lean/Equations.lean#L22) | [ce_geometry](pytorch/equations.py#L101) |
| [S4.E8](math-index.csv#L158) | Sufficient benefit | [benefit](Lean/Equations.lean#L74) | [certificate](pytorch/equations.py#L111) |
| [S4.E9](math-index.csv#L172) | Trained risk bound | [riskBound](Lean/Equations.lean#L76) | [certificate](pytorch/equations.py#L111) |
| [S8.E1](math-index.csv#L241) | Adapter factors | [delta](Lean/Equations.lean#L12) | [forward](pytorch/equations.py#L35) |
| [S8.E2](math-index.csv#L247) | Euclidean coordinates by site | [frob](Lean/Equations.lean#L23) | [truncated_solution](pytorch/equations.py#L75) |
| [S8.E3](math-index.csv#L281) | Square-root weighted coordinates | [hiddenInner](Lean/Equations.lean#L24) | [truncated_solution](pytorch/equations.py#L75) |
| [S8.E4](math-index.csv#L303) | Pairwise regularity input | [smooth](Lean/Equations.lean#L36) | [risk_checks](pytorch/equations.py#L187) |
| [S8.E5](math-index.csv#L318) | Derivative norm envelope | [m1](Lean/Equations.lean#L37) | [certificate](pytorch/equations.py#L111) |
| [S8.E6](math-index.csv#L321) | Operator norm slack | [m1](Lean/Equations.lean#L37) | [risk_checks](pytorch/equations.py#L187) |
| [S8.Ex1](math-index.csv#L334) | Evaluated Taylor remainder | [remainder](Lean/Equations.lean#L40) | [geometry](pytorch/equations.py#L207) |
| [S8.Ex2](math-index.csv#L336) | Integrated quadratic envelope | [quadratic](Lean/Equations.lean#L41) | [certificate](pytorch/equations.py#L111) |
| [S8.E7](math-index.csv#L349) | Frozen calls with adapters | [recur](Lean/Equations.lean#L10) | [recurrent](pytorch/equations.py#L44) |
| [S8.E8](math-index.csv#L368) | Accumulated derivative | [tangent](Lean/Equations.lean#L38) | [tangent](pytorch/equations.py#L67) |
| [S8.E9](math-index.csv#L380) | Minimum norm correction | [pinv](Lean/Equations.lean#L42) | [truncated_solution](pytorch/equations.py#L75) |
| [S8.Ex3](math-index.csv#L411) | Mismatch in hidden coordinates | [unreachable](Lean/Equations.lean#L44) | [geometry](pytorch/equations.py#L207) |
| [S8.E10](math-index.csv#L434) | Sitewise SVD | [truncated](Lean/Equations.lean#L45) | [truncated_solution](pytorch/equations.py#L75) |
| [S8.E11](math-index.csv#L442) | Discarded energy | [tailSq](Lean/Equations.lean#L47) | [truncated_solution](pytorch/equations.py#L75) |
| [S8.E12](math-index.csv#L449) | Orthogonal decomposition | [errorSq](Lean/Equations.lean#L49) | [comparator](pytorch/equations.py#L214) |
| [S8.Ex4](math-index.csv#L468) | First-order residual | [remainder](Lean/Equations.lean#L40) | [geometry](pytorch/equations.py#L207) |
| [S8.Ex5](math-index.csv#L469) | Scaled linear mismatch | [difference_split](Lean/Equations.lean#L150) | [comparator](pytorch/equations.py#L214) |
| [S8.E13](math-index.csv#L470) | Nonlinear distance envelope | [distanceBound](Lean/Equations.lean#L50) | [certificate](pytorch/equations.py#L111) |
| [S8.Ex6](math-index.csv#L473) | Strict distance condition | [improves_distance](Lean/Equations.lean#L56) | [certificate](pytorch/equations.py#L111) |
| [S8.E14](math-index.csv#L504) | Balanced realization | [factorScale](Lean/Equations.lean#L53) | [truncated_solution](pytorch/equations.py#L75) |
| [S8.E15](math-index.csv#L508) | Factor norm | [factorSq](Lean/Equations.lean#L54) | [site_stats](pytorch/equations.py#L166) |
| [S8.Ex7](math-index.csv#L513) | Conditional head loss | [gapCE](Lean/Equations.lean#L66) | [ce_geometry](pytorch/equations.py#L101) |
| [S8.E16](math-index.csv#L526) | Population gradient by input | [grad](Lean/Equations.lean#L63) | [ce_geometry](pytorch/equations.py#L101) |
| [S8.E17](math-index.csv#L531) | CE remainder for transformed logits | [bregman](Lean/Equations.lean#L67) | [ce_remainder](pytorch/equations.py#L153) |
| [S8.E18](math-index.csv#L532) | Pairwise gradient bounds | [gradLip](Lean/Equations.lean#L69) | [risk_checks](pytorch/equations.py#L187) |
| [S8.E19](math-index.csv#L547) | Logit remainder and upper bound | [ceRemainder](Lean/Equations.lean#L104) | [ce_remainder](pytorch/equations.py#L153) |
| [S8.Ex8](math-index.csv#L560) | Gradient difference | [gradLip](Lean/Equations.lean#L69) | [risk_checks](pytorch/equations.py#L187) |
| [S8.E20](math-index.csv#L581) | Directional term | [gapCE](Lean/Equations.lean#L66) | [comparator](pytorch/equations.py#L214) |
| [S8.E21](math-index.csv#L582) | Norm product bound | [margin](Lean/Equations.lean#L72) | [certificate](pytorch/equations.py#L111) |
| [S8.E22](math-index.csv#L589) | Relative error condition | [sufficient](Lean/Equations.lean#L73) | [certificate](pytorch/equations.py#L111) |
| [S8.E23](math-index.csv#L597) | Adjoint derivative | [chainGradient](Lean/Equations.lean#L107) | [pullback](pytorch/equations.py#L162) |
| [S8.E24](math-index.csv#L602) | Gradient smoothness slack | [beta](Lean/Equations.lean#L70) | [risk_checks](pytorch/equations.py#L187) |
| [S8.E25](math-index.csv#L604) | Composite smoothness coefficient | [beta](Lean/Equations.lean#L70) | [certificate](pytorch/equations.py#L111) |
| [S8.Ex9](math-index.csv#L606) | Adjoint identity | [adjoint_identity](Lean/Equations.lean#L140) | [pullback](pytorch/equations.py#L162) |
| [S8.Ex10](math-index.csv#L611) | Gradient difference identity | [gradient_split](Lean/Equations.lean#L113) | [risk_checks](pytorch/equations.py#L187) |
| [S8.Ex11](math-index.csv#L613) | Lipschitz envelope | [gradLip](Lean/Equations.lean#L69) | [risk_checks](pytorch/equations.py#L187) |
| [S8.E26](math-index.csv#L625) | Quadratic descent term | [descent](Lean/Equations.lean#L71) | [certificate](pytorch/equations.py#L111) |
| [S8.Ex12](math-index.csv#L630) | Integrated smoothness envelope | [quadratic](Lean/Equations.lean#L41) | [certificate](pytorch/equations.py#L111) |
| [S8.E27](math-index.csv#L638) | Directional decomposition | [margin](Lean/Equations.lean#L72) | [comparator](pytorch/equations.py#L214) |
| [S8.E28](math-index.csv#L640) | Benefit under a slope bound | [advantage](Lean/Equations.lean#L159) | [certificate](pytorch/equations.py#L111) |
| [S8.E29](math-index.csv#L681) | Spectral condition | [sufficient_iff](Lean/Equations.lean#L122) | [spectral_condition](pytorch/equations.py#L183) |
| [S8.E30](math-index.csv#L711) | Empirical gap and deviation | [nearOptimal](Lean/Equations.lean#L136) | [risk_slack](pytorch/equations.py#L233) |
| [S8.E31](math-index.csv#L713) | Conditional population bound | [trained_bound](Lean/Equations.lean#L83) | [certificate](pytorch/equations.py#L111) |
| [S8.Ex13](math-index.csv#L719) | Optimization and sampling costs | [realized_improvement](Lean/Equations.lean#L127) | [certificate](pytorch/equations.py#L111) |
| [S8.Ex14](math-index.csv#L727) | Parameter count | [dim](Lean/Equations.lean#L19) | [site_stats](pytorch/equations.py#L166) |
| [S8.E32](math-index.csv#L766) | Empirical token mean | [tokenMean](Lean/Equations.lean#L89) | [token_risk](pytorch/equations.py#L59) |
| [S8.E33](math-index.csv#L772) | Finite sequence distribution | [eventProb](Lean/Equations.lean#L90) | [token_measure](pytorch/equations.py#L172) |
| [S8.E34](math-index.csv#L779) | Covering bound | [deviation](Lean/Equations.lean#L97) | [deviation](pytorch/equations.py#L134) |
| [S8.Ex15](math-index.csv#L789) | Log covering number | [cover](Lean/Equations.lean#L92) | [deviation](pytorch/equations.py#L134) |
| [S8.Ex16](math-index.csv#L807) | Scalar tail bound | [hoeffding](Lean/Equations.lean#L93) | [concentration](pytorch/equations.py#L179) |
| [S8.E35](math-index.csv#L814) | Concentration tolerances | [deviations](Lean/Equations.lean#L96) | [concentration](pytorch/equations.py#L179) |
| [S8.Ex17](math-index.csv#L819) | Ratio difference | [ratio_difference](Lean/Equations.lean#L99) | [ratio_difference](pytorch/equations.py#L203) |
| [S8.Ex18](math-index.csv#L832) | Two approximation terms | [deviation](Lean/Equations.lean#L97) | [deviation](pytorch/equations.py#L134) |
