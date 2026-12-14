import pytest
import torch
from Papers.LoopMax.pytorch import equations as m

def test_exact_laws():
    p, q, s = torch.rand(3, 10, 7, dtype=torch.double).softmax(-1)
    torch.testing.assert_close(m.verify_mass(q, p, q), p)
    torch.testing.assert_close(m.suffix_mass(q, s, p), p)
    torch.testing.assert_close(m.verify_mass(p, p, p), p)
    assert m.verify_cost(2, 1, 4) == 5


def test_after_gate():
    s = torch.tensor([.5, .5], dtype=torch.double)
    q = torch.tensor([.75, .25], dtype=torch.double)
    assert m.suffix_mass(q, s, s, by_origin=True)[0].item() == pytest.approx(1/3)
    torch.testing.assert_close(m.suffix_mass(q, s, s), s)
    assert m.verify(torch.tensor([0]), torch.tensor([[1., 0.]]),
                    torch.tensor([[0., 1.], [1., 0.]])) == (0, 1)


def test_draft_loss():
    x = torch.randn(2, 3, 6, requires_grad=True)
    y = torch.zeros(2, 3, dtype=torch.long)
    m.block_loss(x.detach().softmax(-1), x, y).sum().backward()
    assert x.grad.norm() > 0
    z = m.tokens(y[:, 0], 5, 3)
    assert z.tolist() == [[0, 5, 5]]*2
