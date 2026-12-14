import torch
from Papers.FlashLoop.pytorch import equations as eq


def test_full_budget_and_nested_mass():
    q, r = torch.randn(2, 4, dtype=torch.double)
    k, v, a, b = torch.randn(4, 9, 4, dtype=torch.double)
    old, p = eq.attend(q, k, v)
    ids = torch.arange(9)
    out, _, mass = eq.sparse_step(old, q, r, k, a, v, b, ids, 9)
    torch.testing.assert_close(out, eq.attend(r, a, b)[0])
    torch.testing.assert_close(mass, p.sum())
    same, sub, m = eq.sparse_step(old, q, q, k, k, v, v, ids, 3)
    torch.testing.assert_close(same, old)
    _, nested, m2 = eq.sparse_step(same, q, q, k, k, v, v, sub, 1, m)
    torch.testing.assert_close(m2, p[nested].sum())


def test_int4_endpoints_constant_and_tail():
    x = torch.arange(16.0).repeat(3, 1)
    payload = eq.pack4(x, 1, 16)
    assert payload[0].numel() == 24
    torch.testing.assert_close(eq.unpack4(payload), x)
    y, _ = eq.residual_update(torch.ones_like(x), x, torch.tensor([0, 2]), key=True, tail=1)
    torch.testing.assert_close(y[1], torch.ones(16))
    torch.testing.assert_close(y[[0, 2]], x[[0, 2]])


def test_partial_groups_and_active():
    x = torch.randn(13, 9)
    for axis in (0, 1):
        packed = eq.pack4(x, axis, 4)
        assert (eq.unpack4(packed) - x).abs().max() <= packed[2].max() / 2 + 1e-6
    prev = torch.ones(3, 2)
    assert (
        eq.active_tokens(
            prev, prev * torch.tensor([[2.0], [8.0], [1.0]]), torch.tensor([0, 2]), 1
        ).item()
        == 0
    )


def test_repeated_and_sparse_cache():
    x = torch.linspace(-1.0, 1.0, 21).view(7, 3)
    y = eq.unroll(lambda h: h + 0.5, x, 2)
    torch.testing.assert_close(y, x + 1)
    base, _ = eq.reconstruct(x, axis=0, group=4)
    ids = torch.tensor([0, 2, 4, 6])
    restored, payload = eq.residual_update(base, y, ids, key=True, tail=0, group=4)
    torch.testing.assert_close(restored[ids] - base[ids], eq.unpack4(payload))
    torch.testing.assert_close(restored[[1, 3, 5]], base[[1, 3, 5]])
