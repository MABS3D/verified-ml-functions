import torch

from Papers.DecisionUncertainty.pytorch.attribution import (
    additive_log_ratio, coefficient_bootstrap, contention_policy, contestedness, decision_fragility,
    fit_policy_surrogate, gaussian_calibration, held_out_error, hyperbolic_indices, inverse_log_ratio,
    kolmogorov_smirnov, linear_gaussian_shapley, marginal_polynomials, matern_five_halves,
    mean_action_sobol, policy_value_curve, policy_values, polynomial_design, predict_policy_surrogate,
    restricted_isometry_constant, sobol_indices, soft_thompson, sparse_fit, subtrajectory_balance,
    trajectory_balance,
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


def test_alr_pipeline_and_per_action_sobol_aggregate():
    design = torch.tensor([[1., -1, -1], [1, 1, -1], [1, -1, 1], [1, 1, 1]], dtype=torch.float64)
    log_ratio = design[:, 1:] * design.new_tensor([2, 3])
    probability = torch.cat((log_ratio, torch.zeros_like(log_ratio[:, :1])), dim=1).softmax(-1)
    coefficients, loo = fit_policy_surrogate(design, probability)
    torch.testing.assert_close(predict_policy_surrogate(design, coefficients), probability)
    assert (loo < 1e-10).all()
    multi_index = torch.tensor([[0, 0], [1, 0], [0, 1]])
    for effect in mean_action_sobol(coefficients, multi_index):
        torch.testing.assert_close(effect, design.new_tensor([0.5, 0.5]))
    torch.testing.assert_close(restricted_isometry_constant(design, 2), design.new_tensor(0))
    relative, max_error = held_out_error(log_ratio, torch.zeros_like(log_ratio))
    assert relative == 1 and max_error == 9


def test_supplement_calibration_and_contention_set():
    samples = torch.tensor([0.25, 0.75], dtype=torch.float64)
    assert kolmogorov_smirnov(samples) == 0.25
    assert kolmogorov_smirnov(samples, samples.flip(0)) == 0
    assert kolmogorov_smirnov(samples, samples + 1) == 1
    kernel = matern_five_halves(samples[:, None], samples[:, None], 0.7, variance=2.)
    torch.testing.assert_close(kernel.diagonal(), samples.new_full((2,), 2))
    score = samples.new_tensor([4, 10, 9.5, 8])
    assert contestedness(score) == 2
    policy = contention_policy(score, samples.new_tensor([100, 0, 0, 100]), 1., count=2)
    torch.testing.assert_close(policy, samples.new_tensor([0, 0.5, 0.5, 0]))
