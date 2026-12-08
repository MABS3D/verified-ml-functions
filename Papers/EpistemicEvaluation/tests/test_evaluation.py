import torch

from Papers.EpistemicEvaluation.pytorch.evaluation import (
    acceptance_at_coverage, achievable_surface, batch_learning_objective, classification_components,
    conditional_risks, error_reduction, false_positive_at_tpr, gaussian_scores, igd_plus,
    linear_posterior, normalized_areas, normalized_pareto_gap, oracle_surface,
    posterior_regression_components, regression_components, ridge_target_weights, risk_regret_curve,
    rossellini_densities,
)


def test_realized_regret_for_all_scoring_rules():
    p = torch.tensor([[0.7, 0.3], [0.2, 0.8]], dtype=torch.float64)
    q = p.flip(-1)
    for loss in ("log", "brier", "zero-one"):
        t, a, e = classification_components(p, q, loss=loss)
        torch.testing.assert_close(t, a + e)
        assert (e > 0).all()
    for loss in ("absolute", "squared"):
        t, a, e = regression_components(p.new_tensor([0, 4]), p, q, loss=loss)
        torch.testing.assert_close(t, a + e)
        assert (e > 0).all()


def test_selective_and_generalized_tie_curves():
    total = torch.tensor([0.6, 0.4, 1.0], dtype=torch.float64)
    regret = total.new_tensor([0.1, 0.4, 0.0])
    curve = risk_regret_curve(torch.zeros_like(total), total, regret)
    torch.testing.assert_close(curve[:, 1], total.mean().expand_as(total))
    torch.testing.assert_close(curve[:, 2], regret.mean().expand_as(regret))
    actual, norm = normalized_areas(total, total, regret)
    assert norm[0] == 0 and norm[1] > 0 and actual.numel() == 2
    cov, selective, generalized = conditional_risks(total.new_full((3,), 1/3), total.new_tensor([1, 0, 1]), total, regret)
    torch.testing.assert_close(selective * cov, generalized)


def test_directional_surface_and_gaussian_error_reduction():
    a = torch.tensor([0.03, 0.7, 0.5], dtype=torch.float64)
    e = a.new_tensor([0.45, 0.1, 0.2])
    exact = oracle_surface(a + e, a, e, count=3)
    attainable = achievable_surface(a + e, e, a, e, count=8)
    assert igd_plus(exact, exact) == 0 and len(attainable) == 33
    assert normalized_pareto_gap(exact, exact, (a+e).mean(), e.mean()) == 0
    eye = torch.eye(2, dtype=a.dtype)
    mean, cov = linear_posterior(eye, a[:2], a.new_ones(2), prior_precision=1)
    torch.testing.assert_close(cov, 0.5*eye)
    mass = a.new_full((2,), 0.5)
    total, regret, info, reduction = gaussian_scores(eye, mean, cov, a[:2], a.new_ones(2), mass)
    torch.testing.assert_close(total, 1 + regret)
    torch.testing.assert_close(info, a.new_full((2,), 0.5 * torch.tensor(1.5, dtype=a.dtype).log()))
    assert reduction.shape == (2,)
    torch.testing.assert_close(error_reduction(eye, mass, a[:2], torch.zeros(2, 2, 2, dtype=a.dtype)),
                               a[:2].mean().expand(2))


def test_randomized_coverage_and_fpr_apply_same_tie_probability():
    score = torch.tensor([1., 2., 2., 3.], dtype=torch.float64)
    mass = score.new_tensor([0.2, 0.1, 0.5, 0.2])
    accept = acceptance_at_coverage(score, mass, 0.5)
    torch.testing.assert_close(accept, score.new_tensor([1, 0.5, 0.5, 0]))
    torch.testing.assert_close(mass @ accept, score.new_tensor(0.5))
    ood = score.new_tensor([4, 3, 3, 2])
    torch.testing.assert_close(false_positive_at_tpr(score, ood), score.new_tensor((1 + 2 * 0.8) / 4))


def test_posterior_squared_regret_is_variance_and_batch_uses_product_law():
    laws = torch.tensor([[1., 0.], [0., 1.]], dtype=torch.float64)
    values, weights = laws.new_tensor([0, 2]), laws.new_tensor([0.25, 0.75])
    parts = posterior_regression_components(values, laws, weights)
    torch.testing.assert_close(torch.stack(parts), laws.new_tensor([0.75, 0., 0.75]))
    parts = posterior_regression_components(values, laws, weights, loss="absolute")
    torch.testing.assert_close(torch.stack(parts), laws.new_tensor([0.5, 0., 0.5]))
    law = laws.new_tensor([[0.25, 0.75], [0.4, 0.6]])
    risk = laws.new_tensor([[0, 1], [2, 3]])
    torch.testing.assert_close(batch_learning_objective(law, risk), laws.new_tensor(2.1))


def test_synthetic_density_and_ground_truth_fit_follow_appendix():
    x = torch.linspace(0.01, 1., 10001, dtype=torch.float64)
    training, deployment = rossellini_densities(x, (0.35, 0.45))
    torch.testing.assert_close(torch.trapezoid(training, x), x.new_tensor(1), atol=1e-4, rtol=0.)
    torch.testing.assert_close(torch.trapezoid(deployment, x), x.new_tensor(1))
    points = x.new_tensor([0.3, 0.4])
    weighted, _ = rossellini_densities(points, (0.35, 0.45))
    torch.testing.assert_close((weighted[1] / points[1]) / (weighted[0] / points[0]), x.new_tensor(0.02))
    identity = torch.eye(2, dtype=x.dtype)
    torch.testing.assert_close(ridge_target_weights(identity, points, penalty=1), points / 2)
