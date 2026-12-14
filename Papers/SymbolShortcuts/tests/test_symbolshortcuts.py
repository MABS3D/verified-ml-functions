import torch
from Papers.SymbolShortcuts.pytorch import equations as eq


def test_exact_type_counts():
    for shared, count, fit in [(False, 32, 2), (True, 162, 32)]:
        types = list(eq.class_types(shared=shared))
        assert len(types) == count and sum(c for t, c in types) == fit
        assert eq.count_solutions(types, lambda t: 4) == 4 ** (count - fit)
        assert eq.augment_covers(types, {t for t, c in types if not c})
    assert eq.prompt([0, 1, 0], [1, 2], [3, 4]) == ([1, 2, 1, 3, 4], 3)


def test_pinning():
    assert eq.exposure(4, 0)["unpinned"] == 1
    assert eq.exposure(4, 2)["unpinned"] == 1 - 2 / 64
    assert eq.exposure(10, 100000, bias=1)["unpinned"] == 1
    assert eq.pinned(torch.tensor([0, 1, 0]), torch.tensor([0, 1, 1]), 3).tolist() == [
        True,
        False,
        False,
    ]


def test_semantic_and_projected_swap():
    q = torch.tensor([0.7, 0.3], dtype=torch.double, requires_grad=True)
    p = torch.tensor([0.8, 0.15, 0.05], dtype=torch.double)
    loss = eq.semantic_loss(q.log(), p.log(), torch.tensor([2, 0]))
    torch.testing.assert_close(loss, -(q @ p[[2, 0]]).log())
    loss.backward()
    assert q.grad.isfinite().all()
    x, y = torch.eye(2)
    torch.testing.assert_close(eq.interchange(x, y, x[None]), torch.zeros_like(x))


def test_double_lookup_and_power_law():
    rev = "BABA"
    assert eq.lookup_accuracy("A", rev, True, False) == 0
    assert eq.lookup_accuracy("A", rev, True, True) == 1
    assert eq.lookup_accuracy("B", "ABBB", False, True) == 0.5
    assert eq.emergence([0.95, 0.2, 0.95, 0.92], 0.95) == 2
    v = torch.tensor([10, 20, 40])
    torch.testing.assert_close(eq.exponent(v, v**2), torch.tensor(2.0, dtype=torch.double))


def test_role_code_counterexample():
    v = 8
    code = eq.role_code(torch.arange(v), torch.zeros(v), v)
    shifted = eq.steering(code, code.mean(0), -code.mean(0))
    assert shifted.diagonal().gt(0).all()
    assert eq.interchange(code, -code).diagonal().lt(0).all()
