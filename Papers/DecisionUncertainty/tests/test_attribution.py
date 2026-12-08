import torch

from Papers.DecisionUncertainty.pytorch.attribution import (
    additive_log_ratio, coefficient_bootstrap, decision_fragility, gaussian_calibration, hyperbolic_indices,
    inverse_log_ratio, linear_gaussian_shapley, marginal_polynomials, policy_value_curve, policy_values,
    polynomial_design, sobol_indices, soft_thompson, sparse_fit, subtrajectory_balance, trajectory_balance,
)


def test_log_ratio_round_trip_and_softmax_uniform_shift():
    logits = torch.tensor([[2., 4., 1.], [1., 0., 2.]], dtype=torch.float64)
    policy = soft_thompson(logits, 0.7)
    shifted = soft_thompson(logits + logits.new_tensor([[4.], [-3.]]), 0.7)
    torch.testing.assert_close(policy, inverse_log_ratio(additive_log_ratio(policy)))
    torch.testing.assert_close(policy, shifted)
    torch.testing.assert_close(decision_fragility(policy), decision_fragility(shifted))
    torch.testing.assert_close(policy_values(policy, logits[0]), policy_values(shifted, logits[0]))


def test_sparse_empirical_basis_and_sobol_squares():
    rng = torch.Generator().manual_seed(5)
    x = torch.randn(80, 2, dtype=torch.float64, generator=rng)
    basis, exact = marginal_polynomials(x, 2)
    assert exact.all()
    indices = hyperbolic_indices(2, 2, q=1)
    design = polynomial_design(x, basis, indices)
    intended = torch.tensor([2., 0., 0., 3., 0., 0.], dtype=x.dtype)
    y = design @ intended
    fit = sparse_fit(design, y, max_terms=4)
    torch.testing.assert_close(fit.coefficients, intended, atol=1e-10, rtol=0)
    first, total, variance, interaction = sobol_indices(fit.coefficients, indices)
    torch.testing.assert_close(first, y.new_tensor([1., 0.]))
    torch.testing.assert_close(first, total)
    torch.testing.assert_close(variance, y.new_tensor(9))
    torch.testing.assert_close(interaction, y.new_tensor(0))
    bands = coefficient_bootstrap(design, y, fit.active, indices, repeats=10, generator=rng)
    torch.testing.assert_close(bands[0], first.expand(2, -1))
    curve = policy_value_curve(y, design, fit.coefficients, indices, (1, 0))
    torch.testing.assert_close(curve, y.new_tensor([1., 1., 0.]))


def test_trajectory_balance_and_gaussian_shapley():
    forward = torch.tensor([-1., -1.], dtype=torch.float64)
    back = torch.tensor([-2., 0.], dtype=forward.dtype)
    assert trajectory_balance(0.0, 0.0, forward, back) == 0
    partial = subtrajectory_balance(torch.zeros(3, dtype=forward.dtype), forward, back)
    torch.testing.assert_close(partial, forward.new_tensor([1., 0., 1.]))
    covariance = forward.new_tensor([[1., 0.], [0., 2.]])
    phi = linear_gaussian_shapley(covariance, forward.new_tensor([2., 1.]))
    torch.testing.assert_close(phi, forward.new_tensor([2/3, 1/3]))
    truth = torch.ones_like(forward)
    pit, crps, coverage, width = gaussian_calibration(truth, truth, truth)
    torch.testing.assert_close(pit, truth / 2)
    assert coverage == 1 and (crps > 0).all() and (width > 0).all()
