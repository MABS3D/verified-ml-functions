import torch
from Papers.TensorizedEngram.pytorch import equations as eq


def test_cp_and_mode():
    a, b = torch.randn(4, 3), torch.randn(5, 3)
    t = a @ b.T
    torch.testing.assert_close(eq.cp_entry([a, b], [2, 1]), t[2, 1])
    torch.testing.assert_close(eq.mode_product(t, b.T, 1), t @ b)


def test_suffix_and_absorption():
    m = eq.TNGram(7, 4, 4, 3).double()
    a, b, c, d = m.factors
    x = m.latents(torch.tensor([[1, 2, 3, 4]]))[0, -1]
    q = b[2] * c[3] * d[4]
    torch.testing.assert_close(x[2], a[1] * q)
    coeff = eq.suffix_coefficients(a, m.absorbed[0])
    torch.testing.assert_close(x[1], coeff @ (a * q))
    torch.testing.assert_close(x[0], m.absorbed.prod(0) * c[3] * d[4])


def test_memory_grad_and_causality():
    for order in (2, 4):
        m = eq.TNGram(7, 5, order, 3).double()
        h = torch.randn(1, 12, 5, dtype=torch.double, requires_grad=True)
        ids = torch.arange(12)[None] % 7
        out = m(ids, h)
        torch.testing.assert_close(m(ids[:, :8], h[:, :8]), out[:, :8])
        out.sum().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())


def test_rectangular_contraction_and_fused_projection():
    import pytest

    a = torch.arange(15.0).reshape(5, 3)
    c = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0])
    q = torch.tensor([2.0, 4.0, 7.0])
    torch.testing.assert_close(eq.absorb(a, c) * q, c @ (a * q))
    with pytest.raises(ValueError):
        eq.absorb(a, q)
    f = torch.randn(4, 3, dtype=torch.double)
    x = torch.randn(2, 1, 3, dtype=torch.double)
    w = torch.randn(2, 4, 5, dtype=torch.double)
    torch.testing.assert_close((x @ f.T) @ w, x @ eq.fused_projection(f, w))
