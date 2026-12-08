# TwistedMerge: Certified Higher-Order Diagnostics and Abstention for Model Merging

Ting Gong and Shitan Xu. [arXiv:2607.20887v1](https://arxiv.org/abs/2607.20887v1) · [Versioned source with display IDs](https://arxiv.org/html/2607.20887v1)

[Descent](Lean/Descent.lean) · [Certification](Lean/Certification.lean) · [Merging](Lean/Merging.lean) · [Rank and lifts](Lean/Lifts.lean) · [Geometric setup](Lean/Geometry.lean) · [Algorithms 1 and 2](Lean/Pipeline.lean)

## Display equations

The PDF has 135 unnumbered display groups, counting the lines of aligned displays by their arXiv HTML group IDs. The table covers those groups in source order. The IDs can be found in the versioned HTML source.

| arXiv HTML anchors | Lean declarations and meaning |
| --- | --- |
| S2.Ex1–3 | `LearningCover`, `overlap` and `overlapMap` give a covering family, the iterated pullbacks and the overlap maps. |
| S2.Ex4–5 | `DescentData`, `Comparison.H2`, `siteCohomology` and `SiteLiftComparison` represent the finite instance and the distinct cohomology levels. |
| S2.Ex6 | `full_positive_degree_exact` contracts the full tuple complex in any positive degree. `Comparison.full_cocycles_exact` provides the degree-two quotient statement. |
| S2.Ex7–8 | `DataRoles`, `Comparison.frozenSimplex` and `Comparison.frozenSimplex_downward` give the input roles, availability test and downwards closure. |
| S2.Ex9–12 | `defect_stable`, `confidenceBounds`, `confidenceBounds_contains`, `marginDecision`, `margin_validity`, `margin_separated` and `frozen_failure_average` give the estimation event, interval and decisions. |
| S2.Ex13–15 | `family_failure_mass` and `family_simultaneous` sum the individual failure budgets and certify simultaneous coverage. |
| S2.Ex16–17 | `CentralExtension`, `matrixCentralExtension`, `cohomologicalBrauer`, `nTorsion`, `picardMod`, `KummerSequence` and `kummer_image_zero_iff` give the scalar extension and the Kummer exact sequence. |
| S2.Ex18–23 | `triangle`, `triangle_loop`, `triangle_factor`, `twisted_tetrahedron`, `corrected_triangle` and `central_repair_iff` track path order, conjugation and changes of central representatives. |
| S2.Ex24–27 | `centralDelta2`, `Comparison.delta1`, `Comparison.delta2`, `Comparison.cycles`, `Comparison.boundaries`, `Comparison.H2` and `central_tetrahedron` give the coboundary operators, cohomology and central closure. |
| S2.Ex28–36 | `triangle_factor`, `twisted_tetrahedron`, `central_tetrahedron` and `tetra_exact_iff_closed` prove the associativity steps and the constant-edge tetrahedral no-go. |
| S2.Ex37–42 | `Comparison.delta2_delta1`, `Comparison.classOf_eq_zero_iff`, `euclideanBoundary`, `euclideanDefect`, `defect_as_inf`, `defect_lower_bound`, `defect_coboundary_invariant` and `defect_zero_iff_boundary` give the real cochain complex, distance and quotient invariance. |
| S2.Ex43–45 | `harmonicSpace`, `closed_defect_eq_harmonic_norm` and `defect_stable` give the harmonic interpretation and its stability. |
| S2.Ex46–47 | `triangleErrorBound` and `triangle_perturbation` give the polynomial bound under a submultiplicative norm. |
| S2.Ex48–51 | `hodge_spans`, `defect_eq_norm_projection_residual` and `defect_eq_harmonic_norm` give the orthogonal decomposition and quotient norm. |
| S2.Ex52–59 | `defect_stable`, `triple_expansion` and `triangle_perturbation` give the triangle inequality and seven perturbation terms. |
| S2.Ex60–63 | `confidenceBounds_contains`, `separated_threshold` and `projected_error_bound` give the probabilistic premise, separating threshold and projected radius for a Lipschitz coefficient map. |
| S2.Ex64–68 | `chartDifference`, `difference_common_chart` and `difference_independent_chart` prove equivariance in a common chart and its failure under independent gauges. |
| S2.Ex69–72 | `mlp`, `monomialAction`, `monomialFirst`, `monomialSecond`, `relu_monomial` and `mlp_monomial_invariant` formalize the ReLU reparameterization. |
| S2.Ex73–79 | `tetraBoundaryMap`, `tetraDifferential`, `tetraWitness`, `tetra_witness_not_closed`, `tetra_witness_not_exact` and `negativeFaceRate` represent the oriented boundary, the one-negative-face assignment and the sign statistic. |
| S2.Ex80–83 | `period`, `rankIndex`, `classicalPeriodIndexRelation`, `index_divides_realized`, `index_multiples_realized` and `testedLiftThreshold` give the order, rank gcd, rank obstruction and finite search statistic. |
| S2.Ex84–85 | `clock_shift_divisibility` proves the determinant obstruction. |
| S2.Ex86–90 | `HeisenbergGroup`, `heisenbergMultiplier`, `heisenberg_multiplier_cocycle`, `heisenberg_period`, `heisenberg_commutator` and `heisenberg_commutator_nondegenerate` formalize the controlled phase family. `weylMatrix_product`, `weyl_expansion_is_matrix_unit`, `weylEquivalence` and `weyl_equivalence_product` identify the twisted convolution algebra with matrices. `heisenberg_rank_divisible` and `heisenberg_projective_index` prove the exact rank threshold and index. |
| S2.Ex91–99 | `central_lift_residual`, `matrix_projective_lift_residual`, `central_tetrahedron`, `corrected_triangle`, `central_repair_iff`, `matrixCentralExtension` and `SiteLiftComparison` give the fixed-cover lifting obstruction and the hypothesis connecting it to a site-level torsor. |
| S2.Ex100–103 | `rankAdmissible`, `LiftChecks.accepts`, `invariantReadout`, `pooled_path_independent` and `branchMean_permutation` give the lift and readout gates. |
| S3.Ex104–105 | `denseAdapter` and `adapter_gauge_invariant` give the low-rank update and gauge invariance of the individual dense product. |
| S3.Ex106–107 | `tetraWitness`, `reportedPhaseTolerance` and `reportedConfidenceMargin` record the controlled assignment and thresholds. |
| A2.Ex108–111 | `soupFamily`, `greedySoupStep`, `greedySoup_monotone` and `greedySoup_oracle_bound` give the soup family, validation chain and population comparator. |
| A2.Ex112–116 | `rejected_soup_bound` and `validation_envelope` give rejection inequalities and the uniform-risk guarantee. |
| A3.Ex117–118 | `gaugeChangedEdges`, `synchronizedEdge`, `triangle` and `projectedResidual` give the fitted connection and residual projection. |
| A3.Ex119–124 | `inverseError`, `projectionError`, `centralityError`, `centralCoboundaryError`, `closureError`, `structuralGates` and `certificate` give the diagnostics, structural gates and decision. |
| A3.Ex125–128 | `admittedCandidates`, `selectCandidate`, `selected_risk_min`, `candidate_fallback`, `pipeline`, `pipeline_selection_minimal`, `alignmentCost` and `validationCost` give validation selection and leading cost terms. |
| A4.Ex129–133 | `coarseRealization`, `actionArrow`, `cohomologicalBrauer`, `cartanLerayE2`, `DegreeTwoComparison` and `brauer_degree_two_equiv` give the closure of the realized function space, quotient action, torsion and the degree-two Cartan–Leray identification. |
| A5.Ex134–135 | `clock_shift_divisibility`, `heisenberg_operator_product`, `rotation4`, `reflection4`, `dihedral_relations` and `commutator` give the time–frequency relation and the noncommuting loop model. |

## Other mathematical statements

- The refinement result uses `Comparison.restrict_delta1`, `Comparison.restrict_delta2` and `Comparison.restrict_class`. `deleting_a_face_kills` supplies a correction after deleting any face. `barycentric_face_evaluation` verifies the signed last-vertex calculation on each triangle. `subdivision_evaluation` applies it to the refinement.
- `glues_after_central_repair` makes effectiveness of descent explicit. The Kummer short exact sequence, site-level lift criterion and Cartan–Leray comparison are supplied as hypotheses on the ambient geometric category. The finite computations use the displayed comparison complex.
- `root_synchronization` proves exact recovery from a flat rooted connection. `shiftByPotential` and `face_sum_shiftByPotential` preserve the face coboundary when an edge cochain is reduced along a spanning forest. `log_scalar_triangle` proves the additive form of positive central coefficients.
- `synchronizationObjective` gives the anchored rank-space fit. `pairedLossGap`, `pairedGroupMean`, `determinationScore` and `leaveSettingOut` give the paired comparison, held-out R² and experimental strata.
- `projective_admission_requires_all` and `branch_admission_requires_representation` identify the necessary checks for each lift. `pipeline_selection_test_independent` proves that assigning a new test split cannot change the selected predictor.
- The Heisenberg period proof requires at least one Weyl pair. The projective index proof uses a primitive root of order $d$ and $d$ nonzero in the coefficient field. It constructs a realization of rank $d^m$ and proves that every realization has rank divisible by $d^m$.

## Numerical kernels

[Cochains and certification](pytorch/twisted.py) · [Merging and validation](pytorch/merging.py) · [Finite algebra](pytorch/algebra.py) · [Experimental calculations](pytorch/experiments.py) · [Candidate pipeline](pytorch/pipeline.py) · [Tests](tests/test_twisted.py) · [End-to-end examples](tests/test_extensions.py)

| arXiv HTML anchors | PyTorch operation |
| --- | --- |
| S2.Ex1–5 | `ComparisonComplex` stores the finite comparison simplices, and `incidence_matrices` supplies the finite cochain maps. The cover, overlaps and site comparison are categorical constructions in Lean. |
| S2.Ex6 | `full_cech_delta` and `full_cech_contraction` evaluate the alternating differential and insertion of a fixed first index, including repeated vertices. |
| S2.Ex7–8 | `DataRoles` and `ComparisonComplex.freeze` encode candidate data roles and the availability rule. |
| S2.Ex9–15 | `confidence_bounds`, `margin_decision`, `frozen_failure_mass` and `confidence_family` evaluate the interval and probability bounds for prespecified radii and budgets. |
| S2.Ex16–17 | `central_scalar_projection` evaluates the scalar part of the finite matrix residual. The exact sequences are expressed in Lean. |
| S2.Ex18–36 | `path_transport`, `gauge_changed_edges`, `matrix_residuals` and `multiplicative_coboundary` evaluate the ordered products, scalar edge changes and tetrahedron closure. |
| S2.Ex37–45 | `incidence_matrices`, `hodge_decomposition` and `euclidean_defect` supply the cochain complex, closure, coboundary projection and distance. |
| S2.Ex46–63 | `triple_perturbation_terms`, `triangle_error_bound`, `hodge_decomposition`, `euclidean_defect`, `confidence_bounds` and `projected_error_bound` give the expansion, decomposition, interval and projected error. |
| S2.Ex64–72 | `chart_difference` and `relu_gauge` evaluate the parameter difference and the two-layer ReLU chart change. |
| S2.Ex73–79 | `multiplicative_coboundary`, `mu2_edge_witness` and `negative_face_rate` give the oriented sign product, binary feasibility test and raw face statistic. |
| S2.Ex80–85 | `cyclic_obstruction_period`, `realized_rank_index`, `tested_lift_threshold` and `rank_admissible` give the finite cyclic period and the rank tests. |
| S2.Ex86–90 | `clock_shift`, `weyl_multiplier`, `weyl_operator`, `weyl_period_index`, `finite_period_index`, `weyl_to_matrix`, `matrix_to_weyl` and `twisted_convolution` evaluate the finite models. |
| S2.Ex91–99 | `matrix_residuals`, `central_scalar_projection`, `multiplicative_coboundary` and `repaired_connection` evaluate the local scalar residuals and corrections. The site comparison is expressed in Lean. |
| S2.Ex100–103 | `rank_admissible`, `twisted_merge`, `invariant_readout` and `branch_average` implement the lift gates and pooling. |
| S3.Ex104–105 | `adapter_gauge`, `factor_merge`, `dense_merge` and `merge_adapter_factors` evaluate the LoRA update, gauge change and comparison methods. |
| S3.Ex106–107 | `mu2_edge_witness`, `negative_face_rate`, `fit_commutator_phases` and `observed_rate` support the controlled sign and phase decisions and their rates. |
| A2.Ex108–116 | `greedy_soup`, `uniform_risk_error`, `rejected_soup_lower_bound` and `validation_risk_upper_bound` evaluate the candidate search and population-risk bounds. |
| A3.Ex117–124 | `synchronize_tree`, `matrix_residuals`, `certify_cochain`, `certify_cyclic` and `certify_positive_scalars` evaluate fitted overlaps, diagnostics and the three-way certificate. |
| A3.Ex125–128 | `twisted_merge`, `alignment_work` and `validation_work` implement selection and leading computational costs. |
| A4.Ex129–133 | The closure of the realized function space and the étale, stack and group cohomology comparisons are expressed in Lean. |
| A5.Ex134–135 | `clock_shift`, `matrix_commutator`, `dihedral4_table`, `regular_action` and `group_relation_residual` evaluate the two controlled relation systems. |

`restrict_cochain` and `barycentric_subdivision` implement the finite refinement and signed evaluation. The additive solver projects orthogonally. The cyclic solver checks exact closure and computes chordal distance using binary elimination for μ₂ exactness and a bounded search for the minimum when needed. It reports an uncertified state if the search exceeds its budget. Real certificates use the supplied error radius relative to a closed target cochain. Independently measured reverse edges contribute to inverse-consistency error. When only forward fits are supplied, the reverse is defined by inverse.

`twisted_merge` freezes the complex, fits transitions, certifies each candidate and evaluates the selected predictor once on the optional test split. Supply model-specific callbacks for edge fitting and predictor construction, along with the prespecified coefficient systems and confidence radii. Projective overlap checks can use `phase_relation_residuals`. Nonabelian trials submit a relation residual and pass generator invertibility, noncommutation and invariant readout checks. The `allow_lifts=False` option runs the conservative path.

`whiten_factors`, `orthogonal_transitions`, `synchronize_rank_maps` and `cycle_defects` implement the factor-space audit. `least_squares_transition` and `nearest_unitary` implement the learned-chart fit and projection. `paired_group_bootstrap`, `determination_score` and `leave_setting_out_score` evaluate new observations with the same group-level procedures. [Authors’ factor-space alignment](https://github.com/tinggong9/TwistedMerge/blob/b0e1ac47e4b0d7c559f37ba8bc3634ba18f3ca1c/src/lora_gauge_practical.py) · [Authors’ phase detector](https://github.com/tinggong9/TwistedMerge/blob/b0e1ac47e4b0d7c559f37ba8bc3634ba18f3ca1c/src/period_index_detector.py)
