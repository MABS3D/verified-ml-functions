import torch

from Papers.FLARE.pytorch.flare import (
    compare_cross_term, cross_covariance, denoiser_jacobian, diffusion_schedule, directional_bounds,
    exact_propagation, fisher_gauss_newton, fisher_vector_product, flare_sample_and_score, flare_score,
    minimum_norm_covariance, monte_carlo_cross_term, propagated_covariance, ridge_solve_covariance, spectral_jvp_innovation,
    trace_with_precision_operator,
)


def test_fisher_solve_and_restricted_autodiff_match_direct_matrix():
    parameter = torch.tensor([2., 4., 5.], dtype=torch.float64)
    state = parameter.new_tensor([0.5, 2.])

    def model(p, x, time):
        return torch.stack((p[0] * x[0] + p[1], p[2] * x[1] + p[0] * time))

    indices = torch.tensor([0, 2])
    full = denoiser_jacobian(model, parameter, state, 3.0)
    j = denoiser_jacobian(model, parameter, state, 3.0, indices=indices)
    torch.testing.assert_close(j, full[:, indices])
    h = fisher_gauss_newton(torch.stack((j, 2 * j)))
    result = ridge_solve_covariance(h, j, 0.3)
    torch.testing.assert_close(result, j @ torch.linalg.solve(h + 0.3 * torch.eye(2, dtype=j.dtype), j.T))
    measure, selected = flare_score(model, parameter, (state, state), (0, 1), (state, state),
                                    j.new_tensor([1, 0.5]), j.new_tensor([0.1, 0.2]), 0.3,
                                    count=2, generator=torch.Generator().manual_seed(7))
    assert measure > 0 and selected.unique().numel() == 2


def test_exact_cross_term_sign_agrees_with_sample_covariance():
    x = torch.tensor([[1., 0.], [2., 3.], [3., 1.], [0., 4.]], dtype=torch.float64)
    e = 2 * x.roll(1, dims=1)
    a, b = 0.9, 0.3
    covx, cove, cross = cross_covariance(x, x), cross_covariance(e, e), cross_covariance(x, e)
    actual = cross_covariance(a*x-b*e, a*x-b*e)
    torch.testing.assert_close(actual, exact_propagation(covx, cove, cross, a, b))
    lo, hi = directional_bounds(covx.diagonal(), cove.diagonal(), a, b, 0.5)
    assert ((lo <= actual.diagonal()) & (actual.diagonal() <= hi)).all()
    weights = x.new_tensor([a])
    _, estimate, _ = compare_cross_term(weights, x.new_tensor([b]), cove.diagonal()[None], cross.diagonal()[None])
    torch.testing.assert_close(estimate, b*b*cove.trace() - 2*a*b*cross.trace())


def test_unroll_and_minimum_norm_identity():
    beta = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64)
    alpha, product, a, b, noise = diffusion_schedule(beta)
    torch.testing.assert_close(product, alpha.cumprod(0))
    assert noise[0] == 0
    local = torch.diag_embed(beta[:, None].expand(-1, 2))
    direct = torch.zeros_like(local[0])
    for i in reversed(range(3)):
        direct = a[i] ** 2 * direct + b[i] ** 2 * local[i]
    torch.testing.assert_close(propagated_covariance(local, a, b), direct)
    population = beta.new_tensor([[1, 0, 0], [2, 0, 0], [1, 0, 0], [0, 0, 0]])
    query = beta.new_tensor([[2, 3, 0], [1, 0, 1]])
    cov, solution = minimum_norm_covariance(population, query)
    torch.testing.assert_close(cov, query @ torch.linalg.pinv(population.T @ population) @ query.T)
    torch.testing.assert_close(cov.trace(), solution.square().sum())


def test_algorithm_reverse_coefficients_and_matrix_free_reference():
    beta = torch.tensor([0.1, 0.2], dtype=torch.float64)
    alpha, product, a, b, _ = diffusion_schedule(beta)
    torch.testing.assert_close(a, alpha.rsqrt())
    torch.testing.assert_close(b, beta / (alpha * (1 - product)).sqrt())
    assert not torch.allclose(b, diffusion_schedule(beta, convention="appendix")[3])

    def denoise(p, x, time):
        return torch.stack((p[0] * x[0] + p[1], p[1] * x[1] + p[0] * time))

    parameter = beta.new_tensor([0.15, 0.2])
    terminal = beta.new_tensor([0.5, 1.0])
    states, times = (terminal, 2 * terminal), (0, 1)
    reference = terminal
    for t in (1, 0):
        reference = (reference - beta[t] / (1 - product[t]).sqrt() * denoise(parameter, reference, t)) / alpha[t].sqrt()
    result, score, chosen = flare_sample_and_score(denoise, parameter, states, times, terminal, beta, 0.4,
                                                   count=2, generator=torch.Generator().manual_seed(7))
    torch.testing.assert_close(result, reference)
    assert score > 0 and chosen.unique().numel() == 2

    jacobians = torch.stack([denoiser_jacobian(denoise, parameter, x, t) for x, t in zip(states, times)])
    fisher = fisher_gauss_newton(jacobians)
    query = jacobians[0]

    def operator(direction):
        return fisher_vector_product(denoise, parameter, states, times, direction, damping=0.4)

    torch.testing.assert_close(trace_with_precision_operator(query, operator),
                               ridge_solve_covariance(fisher, query, 0.4).trace())
    eigenvalues, eigenvectors = torch.linalg.eigh(fisher)
    actual = spectral_jvp_innovation(denoise, parameter, states[0], times[0], eigenvalues, eigenvectors)
    torch.testing.assert_close(actual, query @ fisher @ query.mT)


def test_shared_noise_cross_term_is_centered_over_posterior_draws():
    center = torch.tensor([3.], dtype=torch.float64)
    a = center.new_tensor([1, 2])
    b = center.new_tensor([0.4, 0.6])

    def denoise(parameters, state, time):
        return parameters

    local, cross = monte_carlo_cross_term(denoise, center, center.new_tensor([4]),
                                          center.new_tensor([[0.7], [0.2]]), a, b,
                                          center.new_tensor([[4]]), center.new_tensor([[-1], [0], [1]]))
    torch.testing.assert_close(local, center.new_tensor([[0.25], [0.25]]))
    torch.testing.assert_close(cross[:, 0], center.new_tensor([-0.15, 0]))
