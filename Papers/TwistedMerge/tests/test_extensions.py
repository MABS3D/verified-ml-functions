from itertools import combinations, product
import math

import pytest
import torch

from Papers.TwistedMerge.pytorch.algebra import (
    dihedral4_table, finite_period_index, fit_commutator_phases, group_relation_residual, least_squares_transition, matrix_to_weyl,
    nearest_unitary, phase_relation_residuals, regular_action, symmetric3_table, twisted_convolution,
    weyl_multiplier, weyl_period_index, weyl_to_matrix,
)
from Papers.TwistedMerge.pytorch.experiments import (
    alignment_work, leave_setting_out_score, merge_adapter_factors, negative_face_rate, observed_rate,
    paired_group_bootstrap, validation_work, whiten_factors,
)
from Papers.TwistedMerge.pytorch.merging import (
    adapter_gauge, chart_difference, clock_shift, dense_merge, realized_rank_index,
    rejected_soup_lower_bound, uniform_risk_error, validation_risk_upper_bound,
)
from Papers.TwistedMerge.pytorch.pipeline import (
    Alignment, Candidate, CoefficientSystem, Cost, DataRoles, GaugeFamily, HolonomyTrial, ProjectiveTrial,
    RankGate, Readout, twisted_merge,
)
from Papers.TwistedMerge.pytorch.twisted import (
    CoefficientObservations, ComparisonComplex, Status, Thresholds, barycentric_subdivision, certify_cochain,
    central_scalar_projection, certify_cyclic, certify_positive_scalars, confidence_family,
    cyclic_obstruction_period, frozen_failure_mass, full_cech_contraction, full_cech_delta,
    gauge_changed_edges, hodge_decomposition, incidence_matrices, mu2_edge_witness,
    multiplicative_coboundary, path_transport, repaired_connection, restrict_cochain,
    strict_descent_residual, triple_perturbation_terms,
)


VERTICES = tuple(range(4))
EDGES = tuple(combinations(VERTICES, 2))
FACES = tuple(combinations(VERTICES, 3))
BOUNDARY = ComparisonComplex(VERTICES, EDGES, FACES)
SOLID = ComparisonComplex(VERTICES, EDGES, FACES, (VERTICES,))
TOL = Thresholds(1e-8, 1e-8, 1e-8, 1e-8, 1e-5, 0.6)
ORACLE = CoefficientObservations(torch.tensor([1, 0, 0, 0]), 0, 0, 0)


def test_full_cech_contraction_and_multiplicative_coboundary():
    cochain = torch.arange(16).reshape(2, 2, 2, 2).square()
    delta = full_cech_delta(cochain, 2)
    recovered = full_cech_delta(full_cech_contraction(cochain, 1), 1) + full_cech_contraction(delta, 1)
    torch.testing.assert_close(recovered, cochain)
    scaled_edges = torch.arange(1, 7, dtype=torch.float64)
    face = multiplicative_coboundary(EDGES, FACES, scaled_edges)
    torch.testing.assert_close(face[0], scaled_edges[0] * scaled_edges[3] / scaled_edges[1])
    torch.testing.assert_close(multiplicative_coboundary(FACES, (VERTICES,), face), torch.ones_like(face[:1]))


def test_triangle_expansion_and_projection_use_the_ordered_products():
    rng = torch.Generator().manual_seed(7)
    x, y, z, u, v, w = torch.randn(6, 2, 2, generator=rng, dtype=torch.float64)
    terms = triple_perturbation_terms(x, y, z, u, v, w)
    assert len(terms) == 7
    torch.testing.assert_close(sum(terms), (x + u) @ (y + v) @ (z + w) - x @ y @ z)
    matrix = torch.tensor([[2.0 + 1j, 0], [1, 4.0 + 1j]], dtype=torch.complex128)
    scalar, residual = central_scalar_projection(matrix)
    torch.testing.assert_close(scalar, matrix.new_tensor(3.0 + 1j))
    assert float(residual) == pytest.approx(math.sqrt(1.5))


def test_period_uses_exact_closure_even_with_a_loose_numeric_threshold():
    assert cyclic_obstruction_period(BOUNDARY, ORACLE.values, 2) == 2
    assert cyclic_obstruction_period(BOUNDARY, 2 * ORACLE.values, 4) == 2
    with pytest.raises(ValueError, match="closed"):
        cyclic_obstruction_period(SOLID, ORACLE.values, 2)
    loose = Thresholds(0, 0, 0, 3, 0, 0.25)
    assert certify_cochain(SOLID, ORACLE, loose, 0, order=2).status == Status.UNCERTIFIED


def test_numeric_rates_population_envelope_and_leading_work():
    probability = torch.tensor([0.75, 0.25], dtype=torch.float64)
    conditional = probability.new_tensor([0.1, 0.5])
    assert frozen_failure_mass(probability, conditional).item() == pytest.approx(0.2)
    negative = ORACLE.values.bool()
    assert negative_face_rate(negative) == 0.25
    assert observed_rate(negative, selected=negative) == 1
    assert observed_rate(negative, selected=torch.zeros_like(negative)) is None
    assert alignment_work(SOLID, 2, 3) == 24 and validation_work(("base", "soup", "sync"), 5) == 15
    assert realized_rank_index((0, 6, 10, 14)) == 2
    torch.testing.assert_close(chart_difference(probability, conditional), probability - conditional)
    epsilon = uniform_risk_error(probability, conditional)
    assert epsilon.item() == pytest.approx(0.65)
    assert validation_risk_upper_bound(0.1, epsilon).item() == pytest.approx(1.4)
    assert rejected_soup_lower_bound(1.0, epsilon, margin=0.4).item() == pytest.approx(0.1)


def test_hodge_projection_and_barycentric_persistence():
    d1, d2 = incidence_matrices(SOLID)
    edge = torch.tensor([2., 1., 0., -3., 4., 1.], dtype=d1.dtype)
    coexact = 2 * d2.T[:, 0]
    c = d1 @ edge + coexact
    parts = hodge_decomposition(SOLID, c)
    torch.testing.assert_close(parts.boundary, d1 @ edge)
    torch.testing.assert_close(parts.coexact, coexact)
    torch.testing.assert_close(parts.harmonic, torch.zeros_like(c))
    torch.testing.assert_close(parts.closure, d2 @ c)
    boundary = hodge_decomposition(BOUNDARY, coexact)
    torch.testing.assert_close(boundary.harmonic, coexact)
    torch.testing.assert_close(boundary.coexact, torch.zeros_like(coexact))

    refinement = barycentric_subdivision(BOUNDARY)
    refined = refinement.pullback(BOUNDARY, ORACLE.values)
    torch.testing.assert_close(refinement.face_chain @ refined, ORACLE.values)
    assert mu2_edge_witness(refinement.complex, refined.bool()) is None
    remaining_faces = FACES[1:]
    torch.testing.assert_close(restrict_cochain(ORACLE.values, FACES, remaining_faces), ORACLE.values[1:])


def test_exact_cyclic_and_real_repairs_and_frozen_confidence_family():
    identity = torch.eye(2, dtype=torch.float64)
    observed = {e: identity for e in EDGES} | {(1, 2): -identity}
    certificate = certify_cyclic(SOLID, observed, TOL, 0, order=2)
    assert certificate.status == Status.TRIVIAL
    repaired = repaired_connection(SOLID, observed, certificate, 1e-8, order=2)
    assert strict_descent_residual(SOLID, repaired) == 0
    assert certify_cochain(BOUNDARY, ORACLE, TOL, 0, order=2).status == Status.NONTRIVIAL
    high_noise = certify_cochain(BOUNDARY, ORACLE, TOL, 0.75, order=2)
    assert high_noise.status == Status.UNCERTIFIED and high_noise.edge_correction is None

    phases = {e: identity.to(torch.complex128) for e in EDGES}
    value = torch.tensor(2j * math.pi / 3, dtype=torch.complex128).exp()
    phases[1, 2] = phases[1, 2] * value
    third = certify_cyclic(SOLID, phases, TOL, 0, order=3, max_states=27)
    assert third.status == Status.TRIVIAL and third.edge_correction is not None
    assert repaired_connection(SOLID, phases, third, TOL.inverse, order=3) is not None

    positive = {e: identity for e in EDGES} | {(1, 2): 2 * identity}
    scalar_cert = certify_positive_scalars(SOLID, positive, TOL, 0)
    assert scalar_cert.status == Status.TRIVIAL
    assert repaired_connection(SOLID, positive, scalar_cert, TOL.inverse) is not None
    intervals, budget = confidence_family([0, 1], [0.2, 0.25], [0.02, 0.03])
    assert intervals == ((0.0, 0.2), (0.75, 1.25)) and budget == 0.05


def test_gauge_changed_paths_are_conjugated_in_the_starting_chart():
    identity = torch.eye(2, dtype=torch.float64)
    observed = {e: identity for e in EDGES} | {(0, 1): torch.diag(identity.new_tensor([2., 3.]))}
    charts = {v: identity + (v + 1) * torch.tensor([[0., 0.25], [0., 0.]], dtype=identity.dtype)
              for v in VERTICES}
    loop = (0, 1, 2, 0)
    previous = path_transport(observed, loop)
    after = path_transport(gauge_changed_edges(observed, charts), loop)
    torch.testing.assert_close(after, torch.linalg.solve(charts[0], previous @ charts[0]))


def test_weyl_inverse_and_convolution_match_the_indexed_sum():
    rng = torch.Generator().manual_seed(7)
    left = torch.randn(4, 4, generator=rng, dtype=torch.complex128)
    right = torch.randn(4, 4, generator=rng, dtype=torch.complex128)
    coords = list(product(range(2), repeat=2))
    names = {coord: i for i, coord in enumerate(coords)}
    direct = torch.zeros_like(left)
    for x, y, xp, yp in product(range(4), repeat=4):
        p = names[tuple((a + b) % 2 for a, b in zip(coords[x], coords[xp]))]
        q = names[tuple((a + b) % 2 for a, b in zip(coords[y], coords[yp]))]
        sign = (-1) ** sum(a * b for a, b in zip(coords[y], coords[xp]))
        direct[p, q] += sign * left[x, y] * right[xp, yp]
    matrix = weyl_to_matrix(left, 2, 2)
    torch.testing.assert_close(matrix_to_weyl(matrix, 2, 2), left)
    torch.testing.assert_close(twisted_convolution(left, right, 2, 2), direct)
    torch.testing.assert_close(weyl_to_matrix(direct, 2, 2), matrix @ weyl_to_matrix(right, 2, 2))
    coefficients = torch.ones(1, 1)
    torch.testing.assert_close(matrix_to_weyl(weyl_to_matrix(coefficients, 1, 1), 1, 1),
                               coefficients.to(torch.complex128))


def test_phase_order_rank_and_regular_actions_are_checked_independently():
    clock, shift = clock_shift(3)
    operators = torch.stack([clock, shift])
    exponents = torch.tensor([[0, 1], [-1, 0]])
    residual = phase_relation_residuals(operators, exponents, 3, observed=operators.clone())
    assert max(residual.centrality.max(), residual.relation.max(), residual.projection.max()) < 1e-12
    fit = fit_commutator_phases(operators, max_root_order=6)
    assert (fit.status, fit.period, fit.index) == ("finite phase model", 3, 3)
    assert fit_commutator_phases(operators, max_root_order=2).status == "uncertain"
    assert fit_commutator_phases(torch.stack((clock, torch.zeros_like(clock)))).status == "singular"
    torch.testing.assert_close(weyl_multiplier(3, torch.tensor([2, 1]), torch.tensor([1, 1])),
                               torch.ones((), dtype=torch.complex128))
    assert weyl_period_index(3, 2) == (3, 9)
    assert finite_period_index(exponents * 2, 4) == (2, 2)
    assert finite_period_index(exponents, 3, max_elements=8) == (3, None)

    for table in (dihedral4_table(), symmetric3_table()):
        action = regular_action(table)
        torch.testing.assert_close(action[:, None] @ action[None, :], action[table])
        assert group_relation_residual(table, action) == 0
        inconsistent = action.clone()
        inconsistent[1] *= 2
        assert group_relation_residual(table, inconsistent) > 0
        for generator in action:
            pool = torch.ones((1, len(action)), dtype=action.dtype) / len(action)
            torch.testing.assert_close(pool @ generator, pool)


def test_learned_projection_whitening_and_phase_preserving_factor_merge():
    anchor = torch.tensor([[1., 2.], [2., 0.], [0., 1.], [1., -1.]], dtype=torch.float64)
    left = torch.stack((anchor, 2 * anchor, anchor / 2))
    right = torch.tensor([[[1., 2.], [0., 1.]], [[1., 0.], [0., 1.]], [[0., 1.], [1., 2.]]], dtype=left.dtype)
    q = left.new_tensor([[[1., 1.], [0., 2.]], [[2., 0.], [1., 1.]], [[1., 0.], [0., 3.]]])
    refit = least_squares_transition(anchor, anchor @ q[0])
    torch.testing.assert_close(refit, q[0])
    orthogonal = nearest_unitary(refit)
    torch.testing.assert_close(orthogonal.T @ orthogonal, torch.eye(2, dtype=left.dtype))
    changed_left, changed_right = adapter_gauge(left, right, q)
    white, companion = whiten_factors(changed_left, changed_right)
    torch.testing.assert_close(white.mT @ white, torch.eye(2, dtype=left.dtype).expand_as(q))
    torch.testing.assert_close(white @ companion, left @ right)
    for method in ("pairwise", "global", "cycle", "dense"):
        original = merge_adapter_factors(left, right, method=method)
        changed = merge_adapter_factors(changed_left, changed_right, method=method)
        torch.testing.assert_close(original.b @ original.a, changed.b @ changed.a)

    angles = torch.tensor([0., 2 * math.pi / 3, 4 * math.pi / 3], dtype=left.dtype)
    distinct = torch.stack((angles.cos(), angles.sin()), dim=-1)[..., None]
    factors = left.new_tensor([[[1., 0.]], [[0., 1.]], [[1., 2.]]])
    fallback = merge_adapter_factors(distinct, factors, method="cycle", cycle_tolerance=0.1)
    assert fallback.decision == "cycle gate: dense SVD" and fallback.cycle_spectral > 1
    db, da = dense_merge(distinct, factors, rank=1)
    torch.testing.assert_close(fallback.b @ fallback.a, db @ da)


def test_group_bootstrap_and_heldout_regression_use_the_declared_units():
    candidate = torch.tensor([3., 3., 5., 8.], dtype=torch.float64)
    baseline = torch.tensor([1., 1., 3., 6.], dtype=candidate.dtype)
    setting = torch.tensor([0, 0, 1, 2])
    mean, envelope = paired_group_bootstrap(candidate, baseline, setting, samples=24,
                                            generator=torch.Generator().manual_seed(81))
    assert mean.item() == 2
    torch.testing.assert_close(envelope, candidate.new_tensor([2., 2.]))
    design = candidate[:, None]
    target = 2 + 3 * candidate
    score, predicted = leave_setting_out_score(design, target, setting)
    torch.testing.assert_close(predicted, target)
    torch.testing.assert_close(score, candidate.new_tensor(1.0))


def test_complete_pipeline_records_rejections_and_uses_holdout_once():
    identity = torch.eye(2, dtype=torch.float64)
    observed = {e: identity for e in EDGES} | {(1, 2): -identity}
    seen = []
    roles = DataRoles("construction", "alignment", "certification", "selection", "test")

    def freeze(data):
        assert data == "construction"
        seen.append("freeze")
        return BOUNDARY

    def align(checkpoints, complex_, data):
        assert checkpoints == () and complex_ is BOUNDARY and data == "alignment"
        seen.append("fit")
        return Alignment(observed, 0.0)

    def cochain(complex_, transitions, projected, data):
        assert complex_ is BOUNDARY and transitions is observed and projected is None and data == "certification"
        seen.append("cochain")
        return ORACLE

    def lift(checkpoints, complex_, fitted, evidence, rank, data):
        assert checkpoints == () and complex_ is BOUNDARY and fitted is observed and data == "certification"
        assert evidence.status == Status.NONTRIVIAL
        seen.append(rank)
        eye = torch.eye(rank, dtype=torch.float64)
        return ProjectiveTrial(Candidate(f"lift {rank}", f"lift {rank}"), 0.01 if rank == 8 else 0,
                               Readout(eye, (eye,), 0))

    def branch(checkpoints, complex_, fitted, data):
        assert data == "certification"
        action = regular_action(dihedral4_table())
        return HolonomyTrial(Candidate("branch", "branch", Cost(8, 8, 8, 8)),
                             Readout(torch.ones(1, 8, dtype=action.dtype), (action[1], action[4]), 0),
                             group_relation_residual(dihedral4_table(), action))

    def strict(checkpoints, complex_, fitted):
        assert strict_descent_residual(complex_, fitted) < 1e-10
        return Candidate("strict", "strict")

    family = GaugeFamily("matrices", align, 0.01, 1e-8, coefficients=(
        CoefficientSystem("edge trace", TOL, 0, order=2),
        CoefficientSystem("oracle witness", TOL, 0, order=2, observe=cochain, rank_gate=RankGate(index=4),
                          ranks=(2, 4, 8), construct_lift=lift),
        CoefficientSystem("noisy witness", TOL, 0.75, order=2, observe=cochain, rank_gate=RankGate(index=4),
                          ranks=(4,), construct_lift=lift),
    ), build_strict=strict, build_branch=branch, trusted_edges=((0, 1), (0, 2), (0, 3)))

    def score(predictor, data):
        assert data in ("selection", "test")
        seen.append((predictor, data))
        return {"ordinary": 2, "strict": 1.5, "lift 4": 1, "branch": 0.5}[predictor] if data == "selection" else 9

    arguments = dict(freeze_complex=freeze, ordinary=lambda _, data: [Candidate(data, "ordinary")],
                     families=[family], validation_loss=score)
    result = twisted_merge((), roles, **arguments)
    assert seen[:2] == ["freeze", "fit"]
    assert [rank for rank in seen if isinstance(rank, int)] == [4, 8]
    assert result.selected.name == "branch" and result.selected.cost.inference == 8 and result.holdout == 9
    assert result.selected.cost.branches == 8
    assert [entry for entry in seen if isinstance(entry, tuple) and entry[1] == "test"] == [("branch", "test")]
    assert {record.kind for record in result.validation} == {
        "ordinary", "synchronized", "corrected", "projective", "branch",
    }
    assert {item.rank for item in result.diagnostics if item.stage == "rank"} == {2}
    assert [item.certificate.status for item in result.diagnostics if item.stage == "central"] == [
        Status.TRIVIAL, Status.NONTRIVIAL, Status.UNCERTIFIED,
    ]
    seen.clear()
    core = twisted_merge((), roles, **arguments, allow_lifts=False)
    assert core.selected.name == "strict" and all(not isinstance(call, int) for call in seen)


def test_nonclosing_coefficients_stop_projective_construction():
    identity = torch.eye(2, dtype=torch.float64)
    alignment = Alignment({e: identity for e in EDGES}, 0.0)

    def unexpected(*_):
        pytest.fail("A failed tetrahedron closure must not reach a lift.")

    system = CoefficientSystem("nonclosing", TOL, 0, order=2, observe=lambda *_: ORACLE,
                               rank_gate=RankGate(index=2), ranks=(2,), construct_lift=unexpected)
    family = GaugeFamily("tables", lambda *_: alignment, 0.0, 0.0, coefficients=(system,))
    result = twisted_merge((), DataRoles(1, 2, 3, 4), freeze_complex=lambda _: SOLID,
                           ordinary=lambda *_: [Candidate("base", None)], families=[family],
                           validation_loss=lambda *_: 0.0)
    assert result.selected.name == "base"
    assert result.diagnostics[-1].certificate.status == Status.UNCERTIFIED
    assert result.diagnostics[-1].certificate.closure == 2


def test_nonabelian_candidate_requires_relations_and_invertible_generators():
    table = dihedral4_table()
    action = regular_action(table)
    pool = torch.ones(1, 8, dtype=action.dtype)
    readout = Readout(pool, (action[1], action[4]), 0)
    singular = Readout(pool * 0, (action[1], action[4] * 0), 0)
    assert readout.checked() and not singular.checked()
    alignment = Alignment({e: action[0] for e in EDGES}, 0.0)
    trial = HolonomyTrial(Candidate("bad branch", None), readout, maximum_relation_residual=0.1)
    result = twisted_merge((), DataRoles(1, 2, 3, 4), freeze_complex=lambda _: BOUNDARY,
                           ordinary=lambda *_: [Candidate("base", None)],
                           families=[GaugeFamily("table", lambda *_: alignment, 0.0, 1e-8,
                                                 build_branch=lambda *_: trial)],
                           validation_loss=lambda *_: 0.0)
    assert result.selected.name == "base"
    assert result.diagnostics[-1].detail == "holonomy relation or readout check failed"
