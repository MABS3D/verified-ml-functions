import torch
import pytest

from Papers.MARVEL.pytorch.marvel import (
    EXPERT_BATCH, EXPERT_MAXIMUM_TOKENS, EXPERT_SAMPLE_COUNTS, EXPERT_SCHEDULE,
    ROUTER_BATCH, ROUTER_EPOCHS, ROUTER_LEARNING_RATE, ROUTING_SAMPLE_COUNT,
    ExpertLoRALinear, RoutedLoRALinear, abstention_examples, calibration_ridge_objective,
    calibration_ridge_weights, causal_token_nll, combine_expert_banks, effective_batch,
    fixed_weight_merge, mean_category_abstention, merge_training_data, route_examples, task_examples,
    lora_linear, mean_routing_weights, model_capability_metrics, paired_forward, query_refusal_rates,
    routed_lora, router_targets, topk_probabilities,
)


def test_training_records_and_category_macro_average():
    task = task_examples(("q0", "q1"), ("a0", "a1"))
    refusal = abstention_examples(("q2", "q3"), "R")
    routing = route_examples(("q4", "q5"), ("a4", "a5"), (True, False), "fallback")
    assert merge_training_data([refusal], task=task, routing=routing) == (
        ("q2", "R"), ("q3", "R"), ("q0", "a0"), ("q1", "a1"), ("q4", "a4"), ("q5", "fallback"),
    )
    with pytest.raises(ValueError):
        task_examples(("q0", "q1"), ("a0",))
    refused = torch.tensor([True, False, False, True])
    groups = torch.tensor([0, 0, 0, 1])
    torch.testing.assert_close(mean_category_abstention(refused, groups, 2), torch.tensor(2 / 3, dtype=torch.float64))
    assert mean_category_abstention(refused, groups, 3) is None
    assert effective_batch(*EXPERT_BATCH) == 8
    assert effective_batch(*ROUTER_BATCH) == 4
    assert (EXPERT_MAXIMUM_TOKENS, EXPERT_SAMPLE_COUNTS, EXPERT_SCHEDULE) == (2048, (200, 800), (60, 10))
    assert (ROUTER_EPOCHS, ROUTER_LEARNING_RATE, ROUTING_SAMPLE_COUNT) == (1, 0.00001, 50)
    assert effective_batch(1, 4, 3) == 12


def test_ordered_bank_and_masked_causal_token_loss():
    b0, b1 = torch.ones(1, 3, 1), torch.full((2, 3, 1), 2.0)
    a0, a1 = torch.ones(1, 1, 2), torch.full((2, 1, 2), 3.0)
    b, a = combine_expert_banks((b0, a0), (b1, a1))
    torch.testing.assert_close(b[:, 0, 0], torch.tensor([1.0, 2.0, 2.0]))
    torch.testing.assert_close(a[:, 0, 0], torch.tensor([1.0, 3.0, 3.0]))
    logits = torch.tensor([[[1., 2., 3.], [2., 1., 0.], [3., 0., 1.], [9., -2., 0.]]], requires_grad=True)
    labels = torch.tensor([[2, 1, -100, 0]])
    expected = -logits.log_softmax(dim=-1)[0, [0, 2], [1, 0]].mean()
    actual = causal_token_nll(logits, labels)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert not logits.grad[0, [1, 3]].any()
    empty_loss = causal_token_nll(logits[:, :1], labels[:, :1])
    assert empty_loss.item() == 0 and empty_loss.requires_grad


def test_supervised_updates_train_only_the_parameters_under_evaluation():
    base = torch.zeros(3, 2, dtype=torch.float64)
    hidden = torch.tensor([[[2., 1.], [0., 1.], [1., 0.]]], dtype=base.dtype)
    labels = torch.tensor([[0, 1, 2]])
    b = torch.tensor([[[1.], [0.], [2.]], [[0.], [2.], [0.]]], dtype=base.dtype)
    a = torch.tensor([[[0.5, 1.]], [[1., 0.5]]], dtype=base.dtype)
    layers = (
        (ExpertLoRALinear(base, b[0], a[0], alpha=2), {"factor_b", "factor_a"}),
        (RoutedLoRALinear(base, torch.eye(2, dtype=base.dtype), b, a, 1), {"gate"}),
    )
    for layer, expected_parameters in layers:
        before = {name: tensor.clone() for name, tensor in layer.state_dict().items()}
        parameters = dict(layer.named_parameters())
        assert parameters.keys() == expected_parameters
        optimizer = torch.optim.SGD(parameters.values(), lr=0.1)
        causal_token_nll(layer(hidden), labels).backward()
        optimizer.step()
        for name, tensor in layer.state_dict().items():
            assert torch.equal(tensor, before[name]) == (name not in expected_parameters)


def test_fixed_and_calibration_weight_controls():
    design = torch.eye(2, dtype=torch.float64)
    target = torch.tensor([2., 4.], dtype=design.dtype)
    weights = calibration_ridge_weights(design, target, 1)
    torch.testing.assert_close(weights, target / 2)
    torch.testing.assert_close(calibration_ridge_weights(design, target, 0), target)
    assert calibration_ridge_objective(design, target, weights, 1) < calibration_ridge_objective(
        design, target, torch.zeros_like(weights), 1
    )
    updates = torch.stack((design, 3 * design))
    torch.testing.assert_close(fixed_weight_merge(updates, weights), 7 * design)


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
