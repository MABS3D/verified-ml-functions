import pytest
import torch
from Papers.Recurloop.pytorch import equations as m

def test_prefix_and_truncation():
    x = torch.ones(2, 4, 3, requires_grad=True)
    identity = lambda h: h
    h = m.recurrence(x, torch.zeros_like(x), [1, 4], 2, identity, .5, identity)
    torch.testing.assert_close(h[:, 0, 0], torch.tensor([1., 1.875]))
    h.sum().backward()
    torch.testing.assert_close(x.grad[:, 0, 0], torch.tensor([1., 1.5]))
    y = m.passes(x, torch.add, 3)
    torch.testing.assert_close(y[2][0, :, 0], torch.tensor([1., 2., 3., 3.]))
    assert m.supervised(y, identity, torch.zeros(2, 4, dtype=torch.long)).item() == pytest.approx(m.math.log(3))


def test_feedback_and_cost():
    e = torch.randn(3, 5, 6)
    identity = lambda x: x
    a = m.fuse(e, e, identity, identity)
    b = m.fuse(e, e, identity, identity, mode="split")
    torch.testing.assert_close(a[..., 0, :], e)
    torch.testing.assert_close(a.mean(-2), b.mean(-2))
    assert m.work(2, [1, 4], 2) == 28
    assert m.costs(1, 1, 1, 1, [1, 1]) == (258, 46, 234)
    assert m.diagnostics(e, e)[0].item() == 1
    assert m.cumulative(torch.ones(2, 2), torch.ones(2, 2), 3, 7)[1] == 2


def test_cache_shift():
    prev = [torch.tensor(2.), torch.tensor(4.)]
    f = lambda e, z, c: (e+z, c+1)
    assert m.cached_step(1., prev, [0, 0], f) == ((1., 3.), (1, 1))
    assert m.cached_step(1., prev, [0, 0], f, False) == ((5.,), (1,))
    assert m.mixed_resources(7, 1, 2, 4) == (4., 4)
