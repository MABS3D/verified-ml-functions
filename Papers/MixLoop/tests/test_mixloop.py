import torch
from Papers.MixLoop.pytorch import equations as eq


def test_adapter_selection_and_merging():
    base = torch.nn.Linear(4, 3).double()
    layer = eq.DepthLinear(base, {1: 1, 2: 2}, 2)
    x = torch.randn(4, 4, dtype=torch.double)
    a, b = layer.factors(2, 1)
    with torch.no_grad():
        b.normal_()
    torch.testing.assert_close(layer(x, 1, 0), base(x))
    torch.testing.assert_close(layer(x, 2, 0), base(x))
    y = layer(x, 2, 1)
    torch.testing.assert_close(y, x @ layer.merged(2, 1).T + base.bias)
    y.sum().backward()
    assert a.grad is not None and base.weight.grad is None
    assert layer.factors(1, 0)[1].grad is None
    shared = eq.DepthLinear(base, {2: 2}, 2, shared=True)
    assert shared.factors(2, 0)[0] is shared.factors(2, 1)[0]
    assert eq.recurrent(lambda h, d, r: h + d + r, 1, 2, shared.calls) == 6


def test_projection_unreachable_and_tail():
    j = torch.eye(9, 8, dtype=torch.double)
    y = j.new_tensor([4, 0, 0, 3, 2, 0, 0, 1, 5])
    result = eq.truncated_solution(j, y, [(2, 2)] * 2, 1, eta=0.5)
    assert result["tau2"] == 10 and result["u"][-1] == 5
    ck = result["ck"]
    torch.testing.assert_close((y - j @ ck).norm(), result["error"])
    torch.testing.assert_close(
        torch.cat([(2 * b @ a).flatten() for a, b in result["factors"]]), ck * 0.5
    )


def test_geometry_and_chain_rule():
    x = torch.randn(3, dtype=torch.double, requires_grad=True)
    w, b = torch.randn(4, 3, dtype=x.dtype), torch.randn(4, dtype=x.dtype)
    pi, v = w[:, 0].softmax(0), torch.ones_like(x)
    loss, grad, curv = eq.ce_geometry(x, w, b, pi, v)
    (g,) = torch.autograd.grad(loss, x, create_graph=True)
    torch.testing.assert_close(g, grad)
    torch.testing.assert_close(torch.autograd.grad(g @ v, x)[0] @ v, curv)
    identity = torch.eye(3, dtype=x.dtype)
    torch.testing.assert_close(eq.tangent([(identity, identity)] * 3, v, identity), 3 * v)


def test_budget_and_certificate():
    assert eq.schedule([1, 2, 3], [17] * 3, 16) == ([[0, 1, 2], [1, 2], [2]], 12, 18)
    args = (1000, 4, 1.0, 0.01, 0.05, 2.0, 4.0, 10, 4)
    t, g = eq.deviation(*args)
    assert t > 0 and g > 0 and eq.deviation(*args, depths=3)[1] > g
    cert = eq.certificate(1, 0.1, 1, 0.5, 1, 1, 0, 1, 0.1, 1, 0, 0.001)
    assert cert["sufficient"] and abs(cert["risk_change"] + 0.033) < 1e-10


def test_ce_bounds_and_token_sampling():
    z, z2 = torch.randn(2, 8, 12, dtype=torch.double)
    residual, upper = eq.ce_remainder(z, z2, torch.arange(8))
    assert (residual >= -1e-12).all() and (residual <= upper + 1e-12).all()
    p = torch.tensor([0.5, 0.5])
    assert eq.token_measure(p, torch.tensor([1, 0]), torch.tensor([1, 3])) == 0.25
    assert eq.spectral_condition(1.0, 1.0, 2.0, 2.0, 1.0)
    assert not eq.spectral_condition(1.0, 1.0, 3.0, 2.0, 1.0)


def test_ratio_and_parameter_radius():
    j = torch.eye(4, dtype=torch.double)
    y = torch.tensor([3.0, 0.0, 0.0, 2.0], dtype=j.dtype)
    solution = eq.truncated_solution(j, y, [(2, 2)], 2, eta=0.5, kappa=2.0)
    n, size = eq.site_stats([(2, 2)], 2, solution["factors"])
    assert n == 8
    torch.testing.assert_close(size, j.new_tensor(2.5))
    logits = torch.tensor([[[1.0, 2.0], [3.0, 0.0]], [[4.0, 1.0], [1.0, 3.0]]])
    labels = torch.tensor([[0, -100], [1, 0]])
    torch.testing.assert_close(
        eq.token_risk(logits, labels),
        torch.nn.functional.cross_entropy(logits[labels >= 0], labels[labels >= 0]),
    )


def test_paired_gradient_split_and_ratio():
    j0, j1 = torch.randn(2, 4, 2, dtype=torch.double)
    q0, q1 = torch.randn(2, 4, dtype=torch.double)
    pair = eq.risk_checks(j0, j1, q0, q1, q0 - q1, 1.0, 1.0, 1.0, 1.0)
    torch.testing.assert_close(pair["pullback_difference"], j0.T @ q0 - j1.T @ q1)
    assert abs(eq.ratio_difference(5.0, 7.0, 2.0, 3.0) - (5 / 7 - 2 / 3)) < 1e-14


def test_projection_and_remainder():
    j = torch.eye(4, dtype=torch.double)
    y = torch.tensor([4.0, 0.0, 0.0, 1.0], dtype=j.dtype)
    sol = eq.truncated_solution(j, y, [(2, 2)], 1, eta=0.5)
    out = eq.comparator(y, sol, j, -y, 0.5)
    torch.testing.assert_close(out["projected"], out["gap_inner"] - out["error_inner"])
    torch.testing.assert_close(out["factor_norm2"], eq.site_stats([(2, 2)], 1, sol["factors"])[1])
    rem, _, sq = eq.geometry(j @ sol["ck"], 0 * y, j, y, sol["ck"])
    assert rem.count_nonzero() == 0
    torch.testing.assert_close(sq, out["mismatch_sq"])
