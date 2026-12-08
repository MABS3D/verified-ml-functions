import torch

from Papers.FrequentistEnsembles.pytorch.ensembles import (
    asymptotic_information, bootstrap_predictions, bootstrap_weights, deep_ensemble, empirical_second_order,
    entropy_derivatives, influence_parameters, laplace_information, nested_bootstrap, through_origin,
)
from Papers.Shared.pytorch.uncertainty import entropy


def test_nested_bootstrap_keeps_data_and_seed_effects_separate():
    p = torch.tensor([[[0.8, 0.2], [0.6, 0.4]], [[0.3, 0.7], [0.1, 0.9]]], dtype=torch.float64)
    data, seed, total = nested_bootstrap(p)
    assert data > seed > 0
    torch.testing.assert_close(total, data + seed)
    torch.testing.assert_close(total, deep_ensemble(p.flatten(0, 1)))
    torch.testing.assert_close(nested_bootstrap(p[:, :1])[1], torch.zeros_like(seed))
    torch.testing.assert_close(nested_bootstrap(p[:1])[0], torch.zeros_like(data))


def test_fisher_binary_specialization_and_entropy_curvature():
    p = torch.tensor([0.3, 0.7], dtype=torch.float64, requires_grad=True)
    jac = p.new_tensor([[0.6, -0.5], [-0.6, 0.5]])
    covariance = p.new_tensor([[0.2, 0.1], [0.1, 0.5]])
    expected = jac[0] @ covariance @ jac[0] / (2 * p[0] * p[1])
    torch.testing.assert_close(asymptotic_information(p, jac, covariance), expected)
    torch.testing.assert_close(laplace_information(p, jac, covariance.inverse(), torch.zeros_like(covariance)), expected)
    gradient = torch.autograd.grad(entropy(p), p, create_graph=True)[0]
    hessian = torch.autograd.grad(gradient.sum(), p, create_graph=True)[0]
    third = torch.autograd.grad(hessian.sum(), p)[0]
    for given, want in zip(entropy_derivatives(p), (gradient, hessian, third)):
        torch.testing.assert_close(given, want)
    laws = torch.stack((p + 0.001, p - 0.001))
    torch.testing.assert_close(empirical_second_order(laws), deep_ensemble(laws), atol=1e-10, rtol=1e-5)


def test_bootstrap_weight_and_influence_mechanisms():
    for scheme in ("dirichlet", "multinomial"):
        weights = bootstrap_weights(8, 4, scheme=scheme, generator=torch.Generator().manual_seed(7))
        torch.testing.assert_close(weights.sum(-1), weights.new_full((4,), 8))
        derived = bootstrap_predictions(lambda row, seed: torch.softmax(row[:2] * seed, dim=0), weights, (1, 2))
        assert derived.shape == (4, 2, 2)
    weights = torch.tensor([1., 2.], dtype=torch.float64)
    influence = torch.eye(2, dtype=weights.dtype)
    torch.testing.assert_close(influence_parameters(weights, weights, influence), weights.new_tensor([1, 3]))
    assert through_origin(weights, weights * 3) == 3
