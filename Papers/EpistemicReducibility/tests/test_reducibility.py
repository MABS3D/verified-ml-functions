import math
import torch

from Papers.EpistemicReducibility.pytorch.reducibility import (
    amplitude_kernel, epistemic_after_probes, epistemic_with_overlap, explicit_block_inverse,
    gaussian_mixture_information, gaussian_probe, gp_mixture_posterior, interpolation_limit,
    observation_value, overlap_bounds, probe_bounds, two_region_floor, two_region_posterior,
)


def test_two_region_exact_values_and_overlap_bound():
    torch.testing.assert_close(epistemic_with_overlap(0, 0, 500), torch.tensor(math.log(2), dtype=torch.float64))
    torch.testing.assert_close(epistemic_after_probes(0, 1), torch.zeros((), dtype=torch.float64))
    for k in (0, 1, 9):
        lower, upper = probe_bounds(0.1, k)
        assert lower <= epistemic_after_probes(0.1, k) <= upper
    lower, upper = overlap_bounds(0.1, 0.15, 20)
    assert lower <= epistemic_with_overlap(0.1, 0.15, 20) <= upper
    torch.testing.assert_close(epistemic_with_overlap(0.1, 0, 20), two_region_floor(0.1))


def test_xor_acquisition_can_create_information():
    law = torch.zeros(2, 2, 2, dtype=torch.float64)
    for j in range(2):
        for y in range(2):
            law[j, y, j ^ y] = 0.25
    first, second = observation_value(law)
    torch.testing.assert_close(first, second)
    torch.testing.assert_close(first, law.new_tensor(-math.log(2)))


def test_schur_screening_and_initialization_inflation():
    context = torch.tensor([[2., 0.1], [0.1, 2.]], dtype=torch.float64)
    cz, b = context.new_tensor([0.3, 0.3]), context.new_tensor([0.2, 0.1])
    a, noise, cstar = 1.5, 0.2, 1.2
    slope, variance, beta = gaussian_probe(context, cz, b, 0.35, 1.1, cstar, noise, a)
    sigma = torch.cat((torch.cat((context, (a * b)[:, None]), dim=1),
                       context.new_tensor([[*(a * b), a*a*cstar+noise]])), dim=0)
    covariance = context.new_tensor([*cz, a * 0.35])
    coefficients = torch.linalg.solve(sigma, covariance)
    torch.testing.assert_close(torch.cat((beta, slope.reshape(1))), coefficients)
    torch.testing.assert_close(variance, 1.1 + noise - covariance @ coefficients)
    torch.testing.assert_close(explicit_block_inverse(context, b, cstar, noise, a), torch.linalg.inv(sigma))
    x = context.new_tensor([[1, 0, 0], [0, 1, 0]])
    weight, observed, true = interpolation_limit(x, context.new_tensor([1, 2]), context.new_tensor([0, 0, 7]),
                                                 context.new_tensor([0, 0, 1]), 3, 1)
    torch.testing.assert_close(weight, context.new_tensor([1, 2, 7]))
    assert observed == 9 * true


def test_realized_two_region_and_gaussian_context_update():
    in_support = torch.zeros(3, dtype=torch.bool)
    labels = torch.tensor([True, False, True])
    likelihood, posterior = two_region_posterior(0.1, in_support, labels)
    torch.testing.assert_close(likelihood, likelihood.new_full((2,), 1 / 8))
    torch.testing.assert_close(posterior, likelihood.new_full((2,), 0.5))
    torch.testing.assert_close(two_region_posterior(0.1, ~in_support, labels)[1], likelihood.new_tensor([0.1, 0.9]))

    correlation = likelihood.new_tensor([[1, 0.3], [0.3, 1]])
    covariance = amplitude_kernel(correlation, likelihood.new_tensor([[1, 1], [1, 2]]))
    prior = likelihood.new_tensor([0.25, 0.75])
    weights, mean, conditional = gp_mixture_posterior(covariance, likelihood.new_tensor([1.2]), prior, 0.25)
    torch.testing.assert_close(weights, prior)
    torch.testing.assert_close(mean[:, 0], likelihood.new_tensor([0.3, 0.6]) * 1.2 / 1.25)
    expected = likelihood.new_tensor([1.25, 4.25]) - likelihood.new_tensor([0.3, 0.6]).square() / 1.25
    torch.testing.assert_close(conditional[:, 0, 0], expected)
    assert gaussian_mixture_information(weights, mean[:, 0], expected) > 0
    torch.testing.assert_close(gaussian_mixture_information(weights, torch.zeros_like(prior), torch.ones_like(prior)),
                               likelihood.new_tensor(0))
