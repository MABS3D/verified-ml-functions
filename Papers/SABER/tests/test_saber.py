import torch

from Papers.SABER.pytorch.saber import (
    ReliabilityProbes, alias_match, choose_side, independent_probe_losses, paired_features,
    pooled_conditional, selective_metrics,
)


def test_reasoning_spans_are_pooled_before_traces():
    hidden = torch.tensor([[[2.0, 0.0], [20.0, 40.0]], [[6.0, 2.0], [10.0, 4.0]]])
    mask = torch.tensor([[True, False], [True, True]])
    pooled = pooled_conditional(hidden, mask)
    torch.testing.assert_close(pooled, torch.tensor([5.0, 1.5]))
    prior, other = torch.tensor([0.25]), torch.tensor([-1.0, 1.0])
    torch.testing.assert_close(paired_features(prior, pooled, other),
                               torch.tensor([0.25, 5.0, 1.5, 0.25, -1.0, 1.0]))


def test_four_cell_routing_and_gold_abstention():
    belief = torch.tensor([[0.8, 0.1], [0.1, 0.8], [0.2, 0.2], [0.9, 0.9]])
    labels = torch.tensor([[True, False], [False, True], [False, False], [True, True]])
    choices = choose_side(belief, 0.5)
    torch.testing.assert_close(choices, torch.tensor([1, 2, 0, 1]))
    torch.testing.assert_close(choose_side(belief, 0.5, prefer_pk=False, abstain=False),
                               torch.tensor([1, 2, 2, 2]))
    values = selective_metrics(labels, choices)
    for name in ("accuracy", "score", "coverage"):
        assert float(values[name]) == 0.75
    for name in ("context_faithfulness", "knowledge_faithfulness", "macro_faithfulness", "abstention_f1"):
        assert float(values[name]) == 1
    assert float(values["risk"]) == 0


def test_alias_matching_is_unicode_aware_and_token_aligned():
    assert alias_match("A ＭＡＩＮ Straße location.", ["main STRASSE"])
    assert alias_match("Café, Lyon", ["cafe\u0301"])
    assert not alias_match("Birmingham", ["ham", ""])


def test_independent_probe_heads_and_training_standardization():
    x = torch.tensor([[1.0, 2.0], [3.0, 2.0], [5.0, 2.0]])
    probes = ReliabilityProbes(2).eval()
    probes.fit_standardization(x)
    torch.testing.assert_close(probes.center, torch.tensor([3.0, 2.0]))
    torch.testing.assert_close(probes.scale, torch.tensor([(8 / 3) ** 0.5, 1.0]))
    logits = probes(x)
    labels = torch.tensor([[True, False], [False, True], [True, True]])
    losses = independent_probe_losses(logits, labels)
    torch.testing.assert_close(losses, (torch.nn.functional.softplus(logits) - logits * labels).mean(0))
    torch.testing.assert_close(probes.beliefs(x), logits.sigmoid())
    losses.sum().backward()
    assert probes.pk_probe[0].weight.grad is not None
    assert probes.ck_probe[0].weight.grad is not None
