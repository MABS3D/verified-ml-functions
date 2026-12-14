import torch
from Papers.SymbolInvariant.pytorch import equations as eq


def test_equivariance_with_cross_attention():
    weight = torch.randn(6, 8, dtype=torch.double, requires_grad=True)
    enc = eq.StreamLayer(8, 2).double().eval()
    dec = eq.StreamLayer(8, 2, ["per", "agg"]).double().eval()

    def run(x):
        h, owner = eq.embed(x, weight, 3)
        memory = enc(h, owner)
        out = dec(h, owner, causal=True, encoder=(memory, owner))
        return eq.project(out, weight, 3)

    x = torch.tensor([2, 4, 5, 6, 5, 0])
    p = torch.tensor([0, 1, 2, 3, 5, 6, 4])
    y = run(x)
    torch.testing.assert_close(y, run(p[x])[:, p])
    y.sum().backward()
    assert weight.grad.isfinite().all()


def test_dummy_and_consistency():
    w = torch.eye(5)
    h, a = eq.embed(torch.tensor([0, 1]), w, 0)
    torch.testing.assert_close(eq.aggregate(h, a), w[:2])
    assert eq.project(h, w, 0).shape == (2, 3)
    assert eq.variants(4, 2) == 12
    assert eq.consistency(torch.tensor([[0], [1]]), torch.tensor([[0, 1], [1, 0]])) == 1


def test_until_cycle():
    trace = torch.tensor([[1, 0], [0, 1], [1, 0]])
    assert eq.evaluate(("U", 0, 1), trace, 1).all()
    assert not eq.evaluate(("U", 0, 1), trace, 2)[2]


def test_causal_attention_and_renaming():
    w = torch.randn(6, 8, dtype=torch.double)
    layer = eq.StreamLayer(8, 2).double().eval()
    x = torch.tensor([4, 0, 5, 1, 2])
    h, a = eq.embed(x, w, 2)
    torch.testing.assert_close(
        layer(h, a, causal=True)[:, :3], layer(h[:, :3], a[:, :3], causal=True)
    )
    perm = torch.tensor([[2, 0, 1]])
    assert eq.inverse_predictions(torch.tensor([[0, 2]]), perm).tolist() == [[1, 0]]
