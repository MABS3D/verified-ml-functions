import pytest
import torch
from Papers.TensorLean.pytorch import equations as m

def test_trace():
    po = torch.tensor([[0, 1, 0], [0, 0, 0], [0, 0, 0]], dtype=torch.bool)
    sync = torch.roll(po, (1, 1), (0, 1))
    conflict = torch.ones_like(po) ^ torch.eye(3, dtype=torch.bool)
    order, ok, race = m.check_trace(po, sync, conflict, torch.tensor([2, 1, 0]))
    assert order[0, 2] and ok and not race.any()
    assert m.check_trace(po, sync, conflict, torch.tensor([0, 1, 2]))[1].item() is False
    assert m.phases(7, 3, 32, 16, torch.tensor([1, 1, 0, 1]), 2, 3)[2].tolist() == [-1, -1, 0, 1]


def test_reductions_and_rounding():
    a, b = torch.randn(4, 7, dtype=torch.double), torch.randn(7, 3, dtype=torch.double)
    torch.testing.assert_close(m.four_lanes(a, b), (a @ b).expand(4, -1, -1))
    torch.testing.assert_close(m.fold(a, a, 2.), m.closed(a, a, 2.))
    z = torch.zeros(4, 1)
    mx = z-float("inf")
    for chunk in a.split(2, dim=-1):
        mx, z = m.online(mx, z, chunk)
    torch.testing.assert_close(mx+z.log(), a.logsumexp(-1, keepdim=True))
    x = torch.tensor([2., 1.])
    y = torch.tensor([1., 2.])
    for name, op in (("sub", torch.sub), ("mul", torch.mul)):
        atol, rtol = m.bound(name, (.01, .01, 2.), (.01, .01, 2.))
        assert m.allclose(op(x+.01, y-.01), op(x, y), atol, rtol).all()
