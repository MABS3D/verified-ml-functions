import pytest
import torch
from Papers.NGramPLE.pytorch import equations as m

def memory(**kw):
    return m.NGramPLE(torch.tensor([0, 0, 1, 2]), 5, sites=2, heads=2, head_width=2,
                      unigram_width=2, table_start=13, **kw).double()


def test_packed_rows_and_runs():
    mod = memory()
    x = torch.tensor([[0, 2, 1, 3]])
    docs = torch.tensor([[2, 1, 2, 2]])
    ys = mod.lookup(x, docs)
    assert ys.shape == (1, 4, 2, 10)
    torch.testing.assert_close(ys[:, 2:], mod.lookup(x[:, 2:]))
    torch.testing.assert_close(ys[:, 0, :, 2:], ys[:, 2, :, 2:])
    assert not torch.equal(ys[:, 0, :, :2], ys[:, 2, :, :2])
    ix = mod.addresses(x, docs)
    torch.testing.assert_close(ys[..., 1, 2:], mod.table(ix)[..., 2:].flatten(-2)*10**.5)


@pytest.mark.parametrize("context,scalar", [(True, False), (False, False), (True, True)])
def test_residual(context, scalar):
    mod = memory(context=context, scalar=scalar)
    x = torch.tensor([[0, 1, 2]])
    h, e = torch.randn(2, 1, 3, 5, dtype=torch.double, requires_grad=True).unbind()
    y = mod(h, e, x, site=1)
    l = mod.layers[1]
    t = mod.lookup(x)[..., 1, :]
    norm = lambda z: torch.nn.functional.rms_norm(z, (z.size(-1),), eps=1e-6)
    u = (t + norm(l.wc(e)))/2**.5 if context else t
    torch.testing.assert_close(y, h + norm(l.wo(torch.nn.functional.gelu(l.wg(h))*u)))
    y.square().sum().backward()
    assert mod.table.weight.grad.abs().sum() > 0
    assert mod.layers[0].wg.weight.grad is None


def test_lion_dense_and_fit():
    mod = memory()
    opt = m.TableLion(mod, .001)
    w = mod.table.weight.detach().clone()
    mod.table.weight.grad = torch.ones_like(w)
    opt.step()
    mod.table.weight.grad.zero_()
    opt.step()
    torch.testing.assert_close(mod.table.weight, w-.01)
    assert m.equivalent(m.dense_loss(2.)) == pytest.approx(2.)
    assert m.lift_ratio(2., 2.) == 1.
