# TwistedMerge: Certified Higher-Order Diagnostics and Abstention for Model Merging

Ting Gong and Shitan Xu. [arXiv:2607.20887v1](https://arxiv.org/abs/2607.20887v1) · [Versioned source with display IDs](https://arxiv.org/html/2607.20887v1)

[Descent](Lean/Descent.lean) · [Certification](Lean/Certification.lean) · [Merging](Lean/Merging.lean) · [Rank and lifts](Lean/Lifts.lean) · [Geometric setup](Lean/Geometry.lean) · [PyTorch certification](pytorch/twisted.py) · [PyTorch merging](pytorch/merging.py) · [Tests](tests/test_twisted.py)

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
| S2.Ex16–17 | `CentralExtension`, `cohomologicalBrauer`, `nTorsion`, `picardMod`, `KummerSequence` and `kummer_image_zero_iff` give the scalar extension and the Kummer exact sequence. |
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
| S2.Ex91–99 | `central_lift_residual`, `central_tetrahedron`, `corrected_triangle`, `central_repair_iff`, `CentralExtension` and `SiteLiftComparison` give the fixed-cover lifting obstruction and the hypothesis connecting it to a site-level torsor. |
| S2.Ex100–103 | `rankAdmissible`, `LiftChecks.accepts`, `invariantReadout`, `pooled_path_independent` and `branchMean_permutation` give the lift and readout gates. |
| S3.Ex104–105 | `denseAdapter` and `adapter_gauge_invariant` give the low-rank update and gauge invariance of the individual dense product. |
| S3.Ex106–107 | `tetraWitness`, `reportedPhaseTolerance` and `reportedConfidenceMargin` record the controlled assignment and thresholds. |
| A2.Ex108–111 | `soupFamily`, `greedySoupStep`, `greedySoup_monotone` and `greedySoup_oracle_bound` give the soup family, validation chain and population comparator. |
| A2.Ex112–116 | `rejected_soup_bound` and `validation_envelope` give rejection inequalities and the uniform-risk guarantee. |
| A3.Ex117–118 | `gaugeChangedEdges`, `synchronizedEdge`, `triangle` and `projectedResidual` give the fitted connection and residual projection. |
| A3.Ex119–124 | `inverseError`, `projectionError`, `centralityError`, `centralCoboundaryError`, `closureError`, `structuralGates` and `certificate` give the diagnostics, structural gates and decision. |
| A3.Ex125–128 | `admittedCandidates`, `selectCandidate`, `selected_risk_min`, `candidate_fallback`, `alignmentCost` and `validationCost` give validation selection and leading cost terms. |
| A4.Ex129–133 | `coarseRealization`, `actionArrow`, `cohomologicalBrauer`, `cartanLerayE2`, `DegreeTwoComparison` and `brauer_degree_two_equiv` give the closure of the realized function space, quotient action, torsion and the degree-two Cartan–Leray identification. |
| A5.Ex134–135 | `clock_shift_divisibility`, `heisenberg_operator_product`, `rotation4`, `reflection4`, `dihedral_relations` and `commutator` give the time–frequency relation and the noncommuting loop model. |

## Other mathematical statements

- The refinement result uses `Comparison.restrict_delta1`, `Comparison.restrict_delta2` and `Comparison.restrict_class`. `deleting_a_face_kills` supplies a correction after deleting any face. `subdivision_evaluation` preserves the evaluation when the oriented refinement sums to the replaced face.
- `glues_after_central_repair` makes effectiveness of descent explicit. The Kummer short exact sequence, site-level lift criterion and Cartan–Leray comparison are supplied as hypotheses on the ambient geometric category. The finite computations use the displayed comparison complex.
- `root_synchronization` proves exact recovery from a flat rooted connection. `pairedLossGap`, `determinationScore` and `leaveSettingOut` give the paired comparison, held-out R² and experimental strata.
- The Heisenberg period proof requires at least one Weyl pair. The projective index proof uses a primitive root of order $d$ and $d$ nonzero in the coefficient field. It constructs a realization of rank $d^m$ and proves that every realization has rank divisible by $d^m$.

## Numerical kernels

The PyTorch code accepts frozen simplices, transition matrices, factors, generators and validation scores. For cyclic coefficients it uses a prespecified root-of-unity group and a caller-supplied confidence radius. The real cochain distance uses orthogonal projection. The cyclic version uses chordal distance with an exact binary feasibility test for μ₂, then a finite search when a nonzero distance is needed. When this search exceeds its budget or a structural gate fails, the certificate is uncertified. Reverse edges may be supplied independently, or obtained by inversion when there is only one estimate. The synchronization kernel constructs a flat connection from a spanning tree, and the lift helpers include the controlled clock–shift representation and invariant branch pooling.
