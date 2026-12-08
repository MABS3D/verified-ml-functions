"""Token-level LoRA routing, supervised targets and MARVEL evaluation."""

import torch
from torch.nn import functional as F
from torch import nn


EXPERT_RANK = 16
EXPERT_ALPHA = 32
EXPERT_SAMPLE_COUNTS = (200, 800)
ROUTING_SAMPLE_COUNT = 50
EXPERT_SCHEDULE = (60, 10)
EXPERT_MAXIMUM_TOKENS = 2048
EXPERT_BATCH = (2, 4)
ROUTER_BATCH = (1, 4)
ROUTER_EPOCHS = 1
ROUTER_LEARNING_RATE = 1e-5


def task_examples(queries, answers):
    return tuple(zip(queries, answers, strict=True))


def abstention_examples(queries, refusal):
    return tuple((query, refusal) for query in queries)


def route_examples(queries, answers, correct, refusal):
    return tuple(
        (query, answer if hit else refusal)
        for query, answer, hit in zip(queries, answers, correct, strict=True)
    )


def merge_training_data(refusal_banks, *, task=(), routing=()):
    return (*tuple(example for bank in refusal_banks for example in bank), *task, *routing)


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


def combine_expert_banks(task, abstention):
    """Concatenate the B and A factors in task-then-abstention order."""
    banks = tuple(bank for bank in (task, abstention) if bank is not None)
    if not banks or any(len(bank) != 2 for bank in banks):
        raise ValueError("Provide at least one expert bank as a pair of B and A tensors.")
    if any(b.ndim != 3 or a.ndim != 3 or b.shape[0] != a.shape[0] or b.shape[2] != a.shape[1]
           for b, a in banks):
        raise ValueError("Expert factors must share an expert axis and matching rank.")
    return tuple(torch.cat(factors, dim=0) for factors in zip(*banks, strict=True))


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


class ExpertLoRALinear(nn.Module):
    """Fit one task or abstention expert while leaving the base layer frozen."""

    def __init__(self, base, factor_b, factor_a, *, alpha=None, bias=None):
        super().__init__()
        self.register_buffer("base", base.detach().clone())
        self.register_buffer("bias", None if bias is None else bias.detach().clone())
        self.factor_b = nn.Parameter(factor_b.detach().clone())
        self.factor_a = nn.Parameter(factor_a.detach().clone())
        self.alpha = alpha

    def forward(self, hidden):
        result = lora_linear(hidden, self.base, self.factor_b, self.factor_a, alpha=self.alpha)
        return result if self.bias is None else result + self.bias


class RoutedLoRALinear(nn.Module):
    """Fit only the router over a frozen base and fixed task and abstention experts."""

    def __init__(self, base, gate, factor_b, factor_a, k, *, alpha=None, bias=None):
        super().__init__()
        self.register_buffer("base", base.detach().clone())
        self.register_buffer("bias", None if bias is None else bias.detach().clone())
        self.register_buffer("factor_b", factor_b.detach().clone())
        self.register_buffer("factor_a", factor_a.detach().clone())
        self.gate = nn.Parameter(gate.detach().clone())
        self.k = k
        self.alpha = alpha

    def forward(self, hidden):
        result = routed_lora(hidden, self.base, self.gate, self.factor_b, self.factor_a, self.k,
                             alpha=self.alpha)
        return result if self.bias is None else result + self.bias


def causal_token_nll(logits, labels, *, ignore_index=-100):
    """Mean negative log likelihood of unmasked next-token targets."""
    if not logits.is_floating_point() or logits.ndim < 2 or not logits.shape[-1]:
        raise ValueError("Logits must have a sequence axis and a nonempty vocabulary.")
    if labels.dtype != torch.long or labels.shape != logits.shape[:-1]:
        raise ValueError("Supply long token labels aligned to the logit rows.")
    prediction = logits[..., :-1, :].reshape(-1, logits.shape[-1])
    target = labels[..., 1:].reshape(-1)
    if prediction.dtype in (torch.float16, torch.bfloat16):
        prediction = prediction.float()
    loss = F.cross_entropy(prediction, target, ignore_index=ignore_index, reduction="sum")
    return loss / (target != ignore_index).sum().clamp_min(1)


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


def mean_category_abstention(refused, categories, n_categories):
    """Return the macro-average across all requested, nonempty refusal categories."""
    if refused.shape != categories.shape or refused.dtype != torch.bool or categories.dtype != torch.long:
        raise ValueError("Provide aligned Boolean refusals and long category IDs.")
    if not isinstance(n_categories, int) or n_categories < 1:
        raise ValueError("The category count must be a positive integer.")
    ids = categories.reshape(-1)
    if ((ids < 0) | (ids >= n_categories)).any():
        raise ValueError("Category IDs must be in [0, n_categories).")
    sizes = torch.bincount(ids, minlength=n_categories)
    if (sizes == 0).any():
        return None
    counts = torch.bincount(ids[refused.reshape(-1)], minlength=n_categories)
    return (counts.to(torch.float64) / sizes).mean()


def effective_batch(per_device, accumulation, devices=1):
    if min(per_device, accumulation, devices) < 1:
        raise ValueError("Batch size, accumulation and device count must be positive.")
    return per_device * accumulation * devices


def fixed_weight_merge(updates, weights):
    if updates.ndim < 1 or weights.shape != (updates.shape[0],):
        raise ValueError("Supply one fixed weight per expert update.")
    return torch.tensordot(weights, updates, dims=1)


def calibration_ridge_objective(predictions, target, weights, penalty):
    return (predictions @ weights - target).square().sum() + penalty * weights.square().sum()


def calibration_ridge_weights(predictions, target, penalty):
    """Fit the regularized linear combination described for the calibration baseline."""
    if predictions.ndim != 2 or not predictions.numel() or target.shape != predictions.shape[:1]:
        raise ValueError("Provide calibration examples by expert with scalar targets.")
    if not 0 <= penalty < float("inf"):
        raise ValueError("The regularization coefficient must be finite and nonnegative.")
    if penalty == 0:
        return torch.linalg.pinv(predictions) @ target
    size = predictions.shape[1]
    penalty_rows = torch.eye(size, device=predictions.device, dtype=predictions.dtype) * penalty ** 0.5
    design = torch.cat((predictions, penalty_rows))
    return torch.linalg.lstsq(design, torch.cat((target, target.new_zeros(size)))).solution
