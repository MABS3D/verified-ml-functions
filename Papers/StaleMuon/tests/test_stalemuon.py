import pytest
import torch
from Papers.StaleMuon.pytorch import equations as m

@pytest.mark.parametrize("steps", [0, 1, 5])
def test_spectral_and_blocks(steps):
    x = torch.randn(2, 7, 4, dtype=torch.double)
    torch.testing.assert_close(m.phi(x, steps), m.spectral(x, steps))
    n, h = torch.diag_embed(torch.tensor([[2., 1., 0.], [0., 0., .1]], dtype=torch.double))
    u, v = m.split(n, h, .5, steps)
    torch.testing.assert_close(u+v, m.delta(n, h, .5, steps))
    torch.testing.assert_close((u+v).square().sum(), u.square().sum()+v.square().sum())
    a, b = m.doses(n, h, 1., 1., steps)
    torch.testing.assert_close(a, b)


def test_history_and_diagnostics():
    g, m0 = torch.randn(2, 2, 3, dtype=torch.double)
    keep, reset = m0, torch.zeros_like(g)
    for t in range(4):
        _, keep, x = m.step(g, keep, g, .01)
        _, reset, y = m.step(g, reset, g, .01)
        torch.testing.assert_close(x-y, m.history(m0, t))
    lo, hi = m.attenuation(torch.tensor([.0001], dtype=torch.double), 5)
    assert 0 < lo < hi
    assert m.exposure(g[None], m0[None], 1., torch.ones(1))[0] == 1
    assert torch.isfinite(m.diagnostics(g, m0)[1]).all()
