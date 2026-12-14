import torch
from Papers.WaitCS.pytorch import equations as eq


def test_roles_normalizer_detach_and_empty_wait():
    x = torch.ones(2, 4, 3, dtype=torch.double, requires_grad=True)
    gain = torch.tensor(2.0, dtype=x.dtype, requires_grad=True)
    q = torch.tensor([0, 2])
    loss = eq.consistency(lambda u: u * gain, x, q)
    torch.testing.assert_close(loss, gain.new_tensor(2 / 5 / 6))
    loss.backward()
    assert x.grad is None and gain.grad > 0
    assert eq.consistency(lambda u: 2 * u, x[1:], q[1:]) == 0
    assert (
        eq.consistency(lambda u: u, x, q, sigma_max=0.1, generator=torch.Generator().manual_seed(7))
        > 0
    )


def test_shallow_clock_and_prefix():
    x = torch.ones(2, 4, 2, dtype=torch.double, requires_grad=True)
    completed = (2 * x.detach().clone()).requires_grad_()
    valid = torch.tensor([[True, True, True, False], [True] * 4])
    ce, a = eq.shallow(
        lambda u: u,
        lambda u: u,
        x,
        completed,
        valid,
        torch.tensor([1, 1]),
        torch.tensor([1, 2]),
        torch.tensor([0, 1]),
    )
    torch.testing.assert_close(ce, torch.tensor(2.0, dtype=x.dtype).log())
    torch.testing.assert_close(a, x.new_tensor((2 / 13 + 3 * 3 / 16) / 4))
    a.backward()
    assert x.grad is not None and completed.grad is None


def test_rollout_masks_and_rotation():
    x = torch.ones(4, 3)
    y, residuals = eq.recovery(lambda u: u, x, x, 0, 2 * x[1:])
    assert len(residuals) == 2 and sum(residuals) == 0
    torch.testing.assert_close(y[1:], 2 * x[1:])
    a, b = torch.eye(3)[:2]
    mid = eq.rotate_towards(a, b, 0.5)
    torch.testing.assert_close(mid.norm(), a.norm())
    torch.testing.assert_close(mid[0], mid[1])
    assert eq.chain(
        torch.tensor([[1, 2, 0]]), torch.tensor([0]), torch.zeros(1, 3, dtype=torch.long)
    ).tolist() == [[0, 1, 2, 0]]


def test_clean_scale_and_tolerance():
    a, b = torch.eye(2)
    torch.testing.assert_close(eq.drift_scale(torch.eye(2)), (b - a).norm())
    assert eq.displacement(a, -a) == 2
    assert eq.relative_error(a, -a) == 2
    assert eq.distance_ratio(a, torch.eye(2), torch.tensor(0), lambda x: x) == 0
    assert eq.scheduled_loss(19999, 2.0, 3.0, 4.0) == 5
    assert eq.scheduled_loss(20000, 2.0, 3.0, 4.0) == 9


def test_predecessor_expected_embedding_and_root():
    table = torch.eye(2)
    x = torch.tensor([[[1.0, 0.0], [2.0, 1.0]]])

    def zero(c, prev):
        return c * 0

    y = eq.predecessor(zero, lambda t: t, table, x, x, mode=3)
    torch.testing.assert_close(y[:, 0], x[:, 0])
    torch.testing.assert_close(y[:, 1], torch.tensor([[0.5, 0.5]]))
    z = eq.predecessor(zero, lambda t: t, table, x, x, mode=2)
    torch.testing.assert_close(z[:, 1], x[:, 1] + y[:, 1])
