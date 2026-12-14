import torch
from Papers.LatentRectification.pytorch import equations as eq


def test_initialization_and_gradients():
    layer = eq.RLD(4, 3, 5, 100.0).double()
    x = torch.randn(2, 6, 4, dtype=torch.double, requires_grad=True)
    y = layer(lambda t: t + 0.1, x, 3)
    torch.testing.assert_close(y, x + 0.3)
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    assert layer.rectifier[-1].bias.grad.abs().sum() > 0
    assert layer.encoder[-1].weight.grad.isfinite().all()


def test_clip_per_token_and_zero():
    delta = torch.tensor([[3.0, 4.0], [0.0, 0.0], [0.0, 1.0]])
    clipped = eq.clip_update(delta, 2, 1e-8)
    torch.testing.assert_close(clipped.norm(dim=1), torch.tensor([2.0, 0.0, 1.0]))


def test_equal_example_weight():
    p = torch.tensor([[[0.8, 0.2], [0.4, 0.6]], [[0.5, 0.5], [0.5, 0.5]]])
    out = eq.sequence_loss(p.log(), torch.tensor([[0, 1], [1, -100]]))
    torch.testing.assert_close(out, -(0.8 * 0.6 * torch.tensor(0.5) ** 2).log() / 4)


def test_threshold_can_override_identity_at_initialization():
    layer = eq.RLD(2, 3, 5, 2.0).double()
    x = torch.ones(3, 2, dtype=torch.double)
    z = x + torch.tensor([3.0, 4.0])
    y, state, eta = layer.step(x, z, x.new_zeros(3, 3))
    assert state.count_nonzero() == 0 and eta.eq(1).all()
    assert ((y - x).norm(dim=-1) < 2.0).all()
    assert not torch.allclose(y, z)
