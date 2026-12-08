import torch

from Papers.FeatureGaps.pytorch.feature_gaps import (
    contrastive_directions, feature_gap, projection_gap, rejection_ratio, select_feature_layers,
    token_coefficients, uncertainty_split, weight_loss,
)


def test_both_cross_entropy_directions_and_the_feature_bound():
    p = torch.tensor([0.75, 0.25], dtype=torch.float64)
    q = torch.tensor([0.2, 0.8], dtype=p.dtype)
    total, data, epistemic = uncertainty_split(p, q)
    torch.testing.assert_close(total, data + epistemic)
    assert uncertainty_split(p, q, reverse=True)[2] != epistemic
    head = torch.tensor([[2., 1.], [1., -2.], [3., 1.]], dtype=p.dtype)
    divergence, bound = projection_gap(head, p, q)
    assert 0 < divergence < bound
    torch.testing.assert_close(projection_gap(head, p, p)[0], torch.zeros_like(divergence))


def test_contrastive_pca_token_readout_and_phase_choice():
    direct = torch.tensor([[1., 1.], [3., 1.], [5., 1.]])
    direction = contrastive_directions(direct, torch.zeros_like(direct))
    torch.testing.assert_close(direction, torch.tensor([1., 0.]))
    projected = token_coefficients(direct, direction, torch.tensor([True, True, False]))
    assert projected == 2
    alpha = torch.tensor([2., 3.])
    weights = torch.tensor([0.5, 2.], requires_grad=True)
    expected = torch.tensor([-1., 3.])
    torch.testing.assert_close(feature_gap(torch.eye(2), alpha, alpha * weights), expected)
    weight_loss(alpha, weights, torch.tensor(True)).backward()
    assert weights.grad.abs().min() > 0


def test_prr_calibration_selects_the_oracle_and_neutralizes_ties():
    correct = torch.tensor([0., 1., 0., 1.])
    scores = torch.stack((1 - correct, torch.ones_like(correct), correct))
    assert torch.isclose(rejection_ratio(scores[1], correct), torch.tensor(0.))
    selector, values = select_feature_layers(scores[None], correct)
    assert selector.item() == 2
    torch.testing.assert_close(values[0, 2], torch.tensor(1.0))
