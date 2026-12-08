from itertools import combinations
import math

import pytest
import torch

from Papers.TwistedMerge.pytorch.merging import (
    adapter_gauge, branch_average, choose_validation_candidate, clock_shift, dense_merge, factor_merge,
    greedy_soup, invariant_readout, rank_admissible, relu_gauge, weyl_operator,
)
from Papers.TwistedMerge.pytorch.merging import tested_lift_threshold as find_lift_threshold
from Papers.TwistedMerge.pytorch.twisted import (
    ComparisonComplex, Status, Thresholds, certify_cyclic, confidence_bounds, cyclic_cochain_diagnostics,
    euclidean_defect, incidence_matrices, margin_decision, matrix_residuals, mu2_edge_witness,
    synchronize_tree, triangle_error_bound,
)


VERTICES = tuple(range(4))
EDGES = tuple(combinations(VERTICES, 2))
FACES = tuple(combinations(VERTICES, 3))
BOUNDARY = ComparisonComplex(VERTICES, EDGES, FACES)
SOLID = ComparisonComplex(VERTICES, EDGES, FACES, (VERTICES,))
TOLERANCES = Thresholds(1e-8, 1e-8, 1e-8, 1e-8, 0.01, 0.7)


def test_complex_construction_checks_all_subfaces_before_edge_fitting():
    known = lambda simplex: simplex != (0, 1, 3)
    comparison = ComparisonComplex.freeze(VERTICES, lambda _: 1, (0.5,) * 4, known)
    assert comparison.edges == EDGES
    assert (0, 1, 3) not in comparison.faces and not comparison.tetrahedra
    with pytest.raises(ValueError):
        ComparisonComplex(VERTICES, EDGES[1:], FACES)
    d1, d2 = incidence_matrices(SOLID)
    torch.testing.assert_close(d2 @ d1, torch.zeros((1, 6), dtype=d1.dtype))


def test_tetrahedral_witness_depends_on_the_comparison_complex():
    one_negative = torch.tensor([1, 0, 0, 0])
    assert mu2_edge_witness(BOUNDARY, one_negative.bool()) is None
    assert cyclic_cochain_diagnostics(BOUNDARY, one_negative, 2) == (0.0, 1.0)
    assert cyclic_cochain_diagnostics(SOLID, one_negative, 2)[0] == 2.0
    punctured = ComparisonComplex(VERTICES, EDGES, FACES[:-1])
    correction = mu2_edge_witness(punctured, one_negative[:-1].bool())
    assert correction is not None
    d1, _ = incidence_matrices(punctured, dtype=torch.int64)
    torch.testing.assert_close((d1 @ correction.long()).remainder(2), one_negative[:-1])
    assert cyclic_cochain_diagnostics(punctured, one_negative[:-1], 2) == (0.0, 0.0)
    assert cyclic_cochain_diagnostics(BOUNDARY, one_negative, 2, max_states=4) == (0.0, None)


def test_real_distance_and_cyclic_certificate_use_their_own_coefficient_metric():
    c = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    defect, correction = euclidean_defect(BOUNDARY, c)
    torch.testing.assert_close(defect, c.new_tensor(0.5))
    d1, _ = incidence_matrices(BOUNDARY)
    torch.testing.assert_close(d1.T @ (c - d1 @ correction), torch.zeros(6, dtype=c.dtype))
    torch.testing.assert_close(euclidean_defect(BOUNDARY, c, rms=True)[0], c.new_tensor(0.25))
    assert margin_decision(confidence_bounds(1, 0.1), 0.01, 0.7) == Status.NONTRIVIAL
    assert margin_decision(confidence_bounds(1, 0.4), 0.01, 0.7) == Status.UNCERTIFIED


def test_planted_edge_error_can_be_removed_by_synchronization():
    identity = torch.eye(2, dtype=torch.float64)
    ordinary = {e: identity for e in EDGES}
    observed = {**ordinary, (1, 2): -identity}
    _, _, before = matrix_residuals(SOLID, observed)
    torch.testing.assert_close(before[(0, 1, 2)], -identity)
    assert certify_cyclic(SOLID, observed, TOLERANCES, 0, order=2).status == Status.TRIVIAL
    projected = synchronize_tree(SOLID, observed, root=0, trusted_edges=((0, 1), (0, 2), (0, 3)))
    for _, triangle in matrix_residuals(SOLID, projected)[2].items():
        torch.testing.assert_close(triangle, identity)
    trap = certify_cyclic(SOLID, observed, TOLERANCES, 0, order=2, projected=projected)
    assert trap.status == Status.UNCERTIFIED and trap.projection > 0
    no_coefficient = certify_cyclic(SOLID, observed, TOLERANCES, 0)
    assert no_coefficient.status == Status.UNCERTIFIED
    wrong_reverse = certify_cyclic(SOLID, {**ordinary, (1, 0): -identity}, TOLERANCES, 0, order=2)
    assert wrong_reverse.status == Status.UNCERTIFIED and wrong_reverse.inverse > 0
    noncentral = certify_cyclic(SOLID, {**ordinary, (1, 2): identity.diag().mul(identity.new_tensor([1, -1])).diag()},
                               TOLERANCES, 0, order=2)
    assert noncentral.status == Status.UNCERTIFIED and noncentral.centrality > 0


def test_triangle_perturbation_polynomial_is_sharp_for_positive_scalars():
    bound, error = 2.0, 0.125
    assert triangle_error_bound(bound, error) == (bound + error) ** 3 - bound ** 3


def test_lora_factor_averaging_depends_on_representatives_but_dense_merge_does_not():
    b = torch.ones(2, 1, 1, dtype=torch.float64)
    a = b.clone()
    gauge = b.new_tensor([[[2.0]], [[1.0]]])
    b_new, a_new = adapter_gauge(b, a, gauge)
    torch.testing.assert_close(b_new @ a_new, b @ a)
    torch.testing.assert_close(factor_merge(b_new, a_new), b.new_tensor([[1.125]]))
    torch.testing.assert_close(factor_merge(b_new, a_new, 1 / gauge), b.new_tensor([[1.0]]))
    torch.testing.assert_close(dense_merge(b_new, a_new), dense_merge(b, a))
    left, right = dense_merge(b_new, a_new, rank=1)
    torch.testing.assert_close(left @ right, dense_merge(b, a))


def test_permutation_and_positive_relu_gauge_preserve_network_predictions():
    w1 = torch.tensor([[2.0, 1.0], [-1.0, 3.0]], dtype=torch.float64)
    b1 = w1.new_tensor([-1.0, 0.1])
    w2 = w1.new_tensor([[2.5, 1.5]])
    x = w1.new_tensor([[1, 2], [-3, 0], [1, -2]])
    changed = relu_gauge(w1, b1, w2, torch.tensor([1, 0]), w1.new_tensor([2.0, 0.5]))

    def run(first, bias, second):
        return (x @ first.T + bias).relu() @ second.T

    torch.testing.assert_close(run(*changed), run(w1, b1, w2))


def test_clock_shift_and_tensor_projective_laws():
    d = 3
    clock, shift = clock_shift(d)
    zeta = torch.polar(torch.tensor(1.0, dtype=torch.float64), torch.tensor(2 * math.pi / d, dtype=torch.float64))
    torch.testing.assert_close(clock @ shift, zeta * (shift @ clock))
    x, y = (1, 2), (2, 0)
    xp, yp = (2, 1), (0, 1)
    left = weyl_operator(d, x, y) @ weyl_operator(d, xp, yp)
    added = weyl_operator(d, [a + b for a, b in zip(x, xp)], [a + b for a, b in zip(y, yp)])
    torch.testing.assert_close(left, zeta ** sum(a * b for a, b in zip(y, xp)) * added)
    assert left.shape == (d ** 2, d ** 2)
    assert not rank_admissible(d, index=d ** 2)
    assert rank_admissible(2 * d ** 2, index=d ** 2)
    assert not rank_admissible(d) and rank_admissible(11, lower_bound=9)
    assert find_lift_threshold([12, 9, 3], lambda r: rank_admissible(r, index=9)) == 9


def test_invariant_readout_for_two_noncommuting_loops():
    identity = torch.eye(4, dtype=torch.float64)
    rotation = identity.roll(1, dims=0)
    reflection = identity[[0, 3, 2, 1]]
    assert not torch.equal(rotation @ reflection, reflection @ rotation)
    pool = torch.full((1, 4), 0.25, dtype=identity.dtype)
    assert invariant_readout(pool, [rotation, reflection], 0)
    assert not invariant_readout(identity[:1], [rotation, reflection], 0)
    features = torch.arange(8, dtype=identity.dtype).reshape(4, 2)
    torch.testing.assert_close(branch_average(rotation @ features), branch_average(features))


def test_validation_envelope_keeps_ordinary_fallback_when_lifts_fail():
    chosen, predictor, risk = greedy_soup(torch.tensor([0.0, 2.0, 6.0]), lambda x: (x - 1) ** 2)
    assert chosen == (0, 1) and predictor == 1 and risk == 0
    score = {"base": 3, "sync": 2, "projective": 0.1, "branch": 1}
    selected = choose_validation_candidate(["base"], ["sync"], [("projective", (True, False, True, True))],
                                           [("branch", (True, False, True))], score.__getitem__)
    assert selected == "sync"
    selected = choose_validation_candidate(["base"], ["sync"], [("projective", (True,) * 4)],
                                           [("branch", (True,) * 3)], score.__getitem__)
    assert selected == "projective"
