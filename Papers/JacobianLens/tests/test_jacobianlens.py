import torch
from Papers.JacobianLens.pytorch import equations as eq


def test_mean_and_pullback():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.double)
    j = eq.mean_jacobian(lambda h: h.square().flip(0), x)
    torch.testing.assert_close(j, torch.tensor([[0.0, 6.0], [4.0, 0.0]], dtype=x.dtype))
    u = torch.eye(2, dtype=x.dtype)
    d = eq.directions(j, u)
    torch.testing.assert_close(d, u.flip(0))
    logits, ranks = eq.readout(x[0], j, u)
    assert ranks.tolist() == [1, 2] and eq.margin(logits, 0, [1]) == 8


def test_transfer_and_erasure():
    a, b = torch.eye(2)
    torch.testing.assert_close(eq.transfer(3 * a + b, a, b), 4 * b)
    torch.testing.assert_close(eq.erase(a + b, torch.stack([a, a])), b)
    proj, cos = eq.dynamics(a, a * 0.25)
    assert proj == -0.75 and cos == -1


def test_pursuit():
    x = torch.tensor([0.01, 1.0, 0.0])
    w, occupied = eq.pursuit(x, torch.eye(3))
    torch.testing.assert_close(w, x)
    assert occupied.tolist() == [False, True, False]


def test_tied_logits_and_recovery():
    u = torch.eye(3)
    _, r = eq.readout(torch.tensor([[0.0, 1.0, 1.0], [2.0, 1.0, 1.0]]), u, u)
    assert r.tolist() == [[3, 1, 1], [1, 2, 2]]
    assert eq.recovery(r[None], [[0, 1, 2]], cutoff=1) == 1
