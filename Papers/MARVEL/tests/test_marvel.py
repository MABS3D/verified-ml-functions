import torch

from Papers.MARVEL.pytorch.marvel import (
    lora_linear, mean_routing_weights, model_capability_metrics, paired_forward, query_refusal_rates,
    routed_lora, router_targets, topk_probabilities,
)


def test_lora_factorization_and_optional_scale():
    x = torch.tensor([[2.0, -1.0]])
    base = torch.tensor([[0.5, 0.5]])
    b, a = torch.tensor([[2.0]]), torch.tensor([[1.0, 3.0]])
    torch.testing.assert_close(lora_linear(x, base, b, a), x @ (base + b @ a).T)
    torch.testing.assert_close(lora_linear(x, base, b, a, alpha=2), x @ (base + 2 * b @ a).T)


def test_topk_masks_full_softmax_and_uses_stable_tie_order():
    logits = torch.tensor([[0.0, 0.0, 0.0], [1.0, 2.0, -1.0]])
    weights, idx = topk_probabilities(logits, 1)
    torch.testing.assert_close(idx, torch.tensor([[0], [1]]))
    torch.testing.assert_close(weights, logits.softmax(-1).gather(-1, idx))
    assert (weights < 1).all()


def test_batched_sparse_forward_and_frozen_parameters():
    x = torch.tensor([[[1.0, 0.1], [0.1, 1.0]]])
    base = torch.tensor([[0.5, 0.5]], requires_grad=True)
    gate = torch.eye(2, requires_grad=True)
    a = torch.tensor([[[1.0, 2.0]], [[0.0, 3.0]]], requires_grad=True)
    b = torch.tensor([[[2.0]], [[-1.0]]], requires_grad=True)
    actual = routed_lora(x, base, gate, b, a, 1)
    dense = (b @ a).detach()
    weights, idx = topk_probabilities(x @ gate.T, 1)
    expected = x @ base.detach().T + torch.einsum("...q,...qoi,...i->...o", weights, dense[idx], x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(routed_lora(x, base, gate, b, a, 0), x @ base.detach().T)
    actual.sum().backward()
    assert gate.grad.abs().sum() > 0
    assert base.grad is None and a.grad is None and b.grad is None


def test_printed_formula_uses_caller_supplied_pairing():
    x = torch.tensor([[2.0, 1.0]])
    base = torch.ones(1, 2)
    task = torch.tensor([[[1.0, 0.0]], [[2.0, 0.0]]])
    refusal = torch.tensor([[[0.0, 2.0]], [[0.0, 3.0]]])
    pairs = torch.tensor([[0, 1], [1, 0]])
    weights = torch.tensor([[0.3, 0.2]])
    torch.testing.assert_close(paired_forward(x, base, task, refusal, pairs, weights), torch.tensor([[5.7]]))


def test_router_labels_and_distinct_abstention_metrics():
    answer = torch.tensor([[1, 2], [3, 4], [5, 6]])
    refused = torch.full_like(answer, 9)
    correct = torch.tensor([True, False, True])
    torch.testing.assert_close(router_targets(correct, answer, refused), torch.tensor([[1, 2], [9, 9], [5, 6]]))
    outcome = torch.tensor([1, 0, 0, -1, 1])
    gold = torch.tensor([False, True, False, False, False])
    assert model_capability_metrics(outcome, gold) == {
        "effective_reliability": 0.2, "reliable_accuracy": 2 / 3, "abstention_accuracy": 0.6,
    }
    assert query_refusal_rates(outcome == 0, gold) == (1, 0.25)
    torch.testing.assert_close(mean_routing_weights(torch.eye(2).reshape(1, 2, 2)), torch.tensor([0.5, 0.5]))
