"""Response-only likelihood, update budgets and reasoning evaluation."""

import torch
from torch.nn import functional as F


def response_loss(logits, targets, response_mask, *, reduction="sum"):
    """Equation (1) on aligned target positions, with prompt tokens masked out."""
    if logits.shape[:-1] != targets.shape or response_mask.shape != targets.shape:
        raise ValueError("Logits, targets and mask must have aligned sequence positions.")
    if response_mask.dtype != torch.bool or reduction not in ("sum", "mean"):
        raise ValueError("Use a Boolean response mask and a sum or mean reduction.")
    if reduction == "mean" and not response_mask.any():
        raise ValueError("Mean response loss requires a scored token.")
    return F.cross_entropy(logits[response_mask], targets[response_mask], reduction=reduction)


def update_budget(epochs, unique_samples):
    if epochs < 0 or unique_samples < 0:
        raise ValueError("Counts must be nonnegative.")
    return epochs * unique_samples


def training_grid():
    epochs = [2 ** i for i in range(9)]
    sizes = [200 * 2 ** i for i in range(9)]
    return [(e, n) for e in epochs for n in sizes if update_budget(e, n) <= 51_200]


def generation_metrics(correct, ended):
    """Return Acc@n, Pass@n, termination and the conditional evaluation counts."""
    if (
        correct.ndim != 2 or not correct.numel() or correct.shape != ended.shape
        or correct.dtype != torch.bool or ended.dtype != torch.bool
    ):
        raise ValueError("Supply Boolean question-by-attempt matrices of the same nonzero shape.")
    term_count = ended.sum()
    joint = (correct & ended).sum()
    return {
        "accuracy_at_n": correct.sum() / correct.numel(),
        "pass_at_n": correct.any(dim=1).sum() / correct.shape[0],
        "termination": term_count / ended.numel(),
        "accuracy_given_termination": joint / term_count if term_count else None,
        "terminated_correct": joint,
        "terminated_wrong": (ended & ~correct).sum(),
    }


def response_token_accuracy(logits, targets, response_mask):
    if logits.shape[:-1] != targets.shape or targets.shape != response_mask.shape:
        raise ValueError("Logits, targets and mask must have aligned positions.")
    if response_mask.dtype != torch.bool or not response_mask.any():
        raise ValueError("Token accuracy requires a nonempty Boolean mask.")
    return (logits[response_mask].argmax(dim=-1) == targets[response_mask]).sum() / response_mask.sum()


def validation_entropy(logits, mask=None):
    probabilities = (logits if mask is None else logits[mask]).softmax(dim=-1)
    if not probabilities.numel():
        raise ValueError("Entropy requires at least one scored token and one class.")
    return -torch.special.xlogy(probabilities, probabilities).sum(dim=-1).mean()


def first_accuracy_crossing(epochs, accuracy, threshold):
    if epochs.ndim != 1 or epochs.shape != accuracy.shape:
        raise ValueError("Supply one accuracy per epoch in chronological order.")
    crossed = epochs[accuracy >= threshold]
    return int(crossed[0]) if crossed.numel() else None
