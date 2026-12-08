"""Token-level routing over a frozen base linear layer and frozen LoRA banks."""

import torch
from torch.nn import functional as F


def router_targets(correct, answer_tokens, abstention_tokens):
    """Build routing labels from the frozen task expert's correctness on validation."""
    if (
        correct.dtype != torch.bool or answer_tokens.shape != abstention_tokens.shape
        or answer_tokens.shape[:correct.ndim] != correct.shape
    ):
        raise ValueError("Provide one frozen-task correctness flag per aligned answer and refusal.")
    mask = correct.reshape(correct.shape + (1,) * (answer_tokens.ndim - correct.ndim))
    return torch.where(mask, answer_tokens, abstention_tokens)


def lora_linear(x, base, factor_b, factor_a, *, alpha=None):
    """Use the printed unscaled update by default, or alpha/rank for scaled LoRA."""
    rank = factor_a.shape[-2]
    if rank == 0:
        raise ValueError("The LoRA rank must be positive.")
    scale = 1 if alpha is None else alpha / rank
    return F.linear(x, base) + scale * F.linear(F.linear(x, factor_a), factor_b)


def topk_probabilities(logits, k):
    """Mask a full-softmax distribution, with ties resolved in expert index order."""
    if logits.ndim == 0 or not logits.shape[-1] or not 0 <= k <= logits.shape[-1]:
        raise ValueError("Top k must fit a nonempty expert bank.")
    probabilities = logits.softmax(dim=-1)
    indices = logits.argsort(dim=-1, descending=True, stable=True)[..., :k]
    return probabilities.gather(-1, indices), indices


def routed_lora(x, base, gate, factor_b, factor_a, k, *, alpha=None):
    """Route each token to k experts. The base and expert factors are frozen."""
    if base.ndim != 2 or gate.ndim != 2 or factor_a.ndim != 3 or factor_b.ndim != 3:
        raise ValueError("Expected a base, a router and stacked expert factors.")
    out_width, in_width = base.shape
    experts, rank, factor_width = factor_a.shape
    if (
        x.ndim == 0 or x.shape[-1] != in_width or not rank or factor_width != in_width
        or gate.shape != (experts, in_width) or factor_b.shape != (experts, out_width, rank)
    ):
        raise ValueError("The input, router and factor-bank dimensions must agree.")
    scale = 1 if alpha is None else alpha / rank
    tokens = x.reshape(-1, in_width)
    weights, indices = topk_probabilities(F.linear(tokens, gate), k)
    combined = F.linear(tokens, base.detach())
    for i, (a, b) in enumerate(zip(factor_a.detach(), factor_b.detach())):
        positions, slots = torch.where(indices == i)
        if positions.numel():
            updates = F.linear(F.linear(tokens[positions], a), b)
            combined = combined.index_add(0, positions, scale * weights[positions, slots, None] * updates)
    return combined.reshape(*x.shape[:-1], out_width)


def paired_forward(x, base, task, abstention, pairs, weights):
    """Evaluate the printed formula with an explicit pair of expert indices per weight."""
    if pairs.ndim != 2 or pairs.shape[1] != 2 or weights.shape != (*x.shape[:-1], pairs.shape[0]):
        raise ValueError("Provide one pair and one routed coefficient per summand.")
    delta = task[pairs[:, 0]] + abstention[pairs[:, 1]]
    return F.linear(x, base) + torch.einsum("...e,eoi,...i->...o", weights, delta, x)


def model_capability_metrics(outcome, should_abstain):
    """Outcomes use 1 for a correct answer, -1 for a wrong answer, and 0 for abstention."""
    if (
        not outcome.numel() or outcome.shape != should_abstain.shape or should_abstain.dtype != torch.bool
        or not ((outcome == -1) | (outcome == 0) | (outcome == 1)).all()
    ):
        raise ValueError("Supply aligned outcomes and Boolean reference abstention labels.")
    correct, wrong, refused = outcome == 1, outcome == -1, outcome == 0
    accepted = int((~refused).sum())
    return {
        "effective_reliability": (int(correct.sum()) - int(wrong.sum())) / outcome.numel(),
        "reliable_accuracy": int(correct.sum()) / accepted if accepted else None,
        "abstention_accuracy": int((correct | (refused & should_abstain)).sum()) / outcome.numel(),
    }


def query_refusal_rates(refused, should_abstain):
    if refused.shape != should_abstain.shape or refused.dtype != torch.bool or should_abstain.dtype != torch.bool:
        raise ValueError("Supply aligned Boolean observations and reference decisions.")
    return tuple(
        int(refused[group].sum()) / int(group.sum()) if group.any() else None
        for group in (should_abstain, ~should_abstain)
    )


def mean_routing_weights(weights):
    """Average a tensor shaped (... observations or layers, experts) over its observations."""
    if weights.ndim < 2 or not weights.numel():
        raise ValueError("Supply at least one observation for each expert.")
    return weights.mean(dim=tuple(range(weights.ndim - 1)))
