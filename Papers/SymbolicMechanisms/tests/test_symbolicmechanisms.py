import torch
from Papers.SymbolicMechanisms.pytorch import equations as eq


def test_roles_and_inverse():
    x = torch.randn(4, 3, 5, dtype=torch.double)
    labels = torch.tensor([True, False, False, True])
    a, b = eq.roles(x, labels)
    y = eq.intervene(x, labels, a, b)
    torch.testing.assert_close(y[labels].mean(0), a)
    torch.testing.assert_close(eq.intervene(y, ~labels, a, b), x)


def test_bindings_and_mediation():
    x = torch.tensor([[42, 3, 11, 6, 42]])
    swapped, reversed_attrs = eq.binding_trials(x)
    assert eq.binding(x) == eq.binding(swapped) == 3 and eq.binding(reversed_attrs) == 6
    assert (
        eq.mediation(
            torch.tensor([[0.0, 1.0]]),
            torch.tensor([[3.0, 0.0]]),
            torch.tensor([0]),
            torch.tensor([1]),
        )
        == 4
    )
    heads = torch.stack((torch.ones(2, 2), torch.eye(2)))
    torch.testing.assert_close(
        eq.weighted_similarity(heads, torch.tensor([0.0, 2.0])), torch.eye(2)
    )


def test_attention_control():
    x = torch.tensor([[2.0], [4.0]])
    out = eq.mlp_attention(x, x, x, torch.zeros(1, 2), None, torch.ones(1, 1), None)
    torch.testing.assert_close(out, torch.tensor([[2.0], [3.0]]))
    assert eq.bias_pools(10, 1, True)[0].tolist() == list(range(5, 10))


def test_matched_rule_and_common_projection():
    a, b, u, v = eq.matched_prompts(torch.tensor([[2, 3, 5, 6]]))
    assert a[0, 2] == b[0, 2] and u == 5 and v == 6
    x = torch.randn(2, 5, 4, dtype=torch.double)
    p, axes, s = eq.joint_pca(x, 4)
    torch.testing.assert_close(p @ axes, x - x.mean((0, 1)))
    torch.testing.assert_close(s, p.flatten(0, 1).norm(dim=0))
