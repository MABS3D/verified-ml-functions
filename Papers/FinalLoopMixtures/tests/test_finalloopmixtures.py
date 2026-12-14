import pytest
import torch
from Papers.FinalLoopMixtures.pytorch import equations as m

def test_gradient_and_bounds():
    x, eta = (torch.randn(7, 4, dtype=torch.double, requires_grad=True) for _ in range(2))
    nll, r, lo, hi = m.diagnostics(x, eta)
    assert (lo <= nll+1e-12).all() and (nll <= hi+1e-12).all()
    dx, de = torch.autograd.grad(nll.sum(), (x, eta))
    torch.testing.assert_close(dx, r)
    torch.testing.assert_close(de, eta.softmax(-1)-r)
    torch.testing.assert_close(m.differential(x, eta, x, eta), (dx*x+de*eta).sum(-1))


def test_shared_and_nonzero_offsets():
    x, e = torch.randn(2, 2, 5, 3)
    net = m.FinalMixture(3, 3)
    ident = lambda h: h
    y = net(x, e, ident, ident, ramp=0.)
    torch.testing.assert_close(y, (x+e).log_softmax(-1))
    loss = -net(x, e, ident, ident)[..., 0].mean()
    loss.backward()
    assert net.out[0].weight.grad.norm() > 0
    torch.testing.assert_close(m.weighted(torch.ones(5)), torch.tensor(1.))
    assert m.costs(2, 4, 1, 10, 4, 2, 30)[-1] == 1.25


def test_oracles():
    x = torch.eye(2)
    mass, gap, _, _ = m.oracles(x, torch.zeros(2), 0)
    assert mass > 1 and 0 <= gap <= m.math.log(2)
    torch.testing.assert_close(m.boosted_weights(3, 2), torch.tensor([1., 2., 6.])/9)
