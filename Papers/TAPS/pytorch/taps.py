"""Accuracy rewards, confidence ranking and risk–coverage diagnostics."""

import torch

from Papers.ScalingPastMemorization.pytorch.scaling import auroc


def accuracy_reward(valid_correct):
    return torch.where(valid_correct, 1.0, -1.0)


def truth_rl_reward(outcomes, abstention_reward):
    """Use 1 for correct, -1 for wrong, and 0 for a valid abstention."""
    if not ((outcomes == 1) | (outcomes == 0) | (outcomes == -1)).all():
        raise ValueError("Encode outcomes as 1, -1 or 0.")
    return torch.where(outcomes == 0, abstention_reward, outcomes)


def accept_by_confidence(scores, threshold):
    return scores >= threshold


def rank_by_confidence(scores, *, tie_order=None, generator=None):
    """Random tie order by default, with a supplied permutation for repeatable comparisons."""
    if scores.ndim != 1 or not scores.isfinite().all():
        raise ValueError("Provide a vector of valid finite confidence scores.")
    if tie_order is None:
        tie_order = torch.randperm(scores.numel(), device=scores.device, generator=generator)
    else:
        expected = torch.arange(scores.numel(), device=scores.device)
        if (
            tie_order.dtype != torch.long or tie_order.device != scores.device
            or tie_order.shape != expected.shape or not torch.equal(tie_order.sort().values, expected)
        ):
            raise ValueError("A supplied tie order must be a permutation of the candidate indices.")
    return tie_order[scores[tie_order].argsort(descending=True, stable=True)]


def risk_coverage_curve(ranked_error, *, total_questions=None):
    """Right-endpoint prefix risks. The full denominator also supports a native partial curve."""
    if ranked_error.ndim != 1 or ranked_error.dtype != torch.bool:
        raise ValueError("Provide a Boolean error indicator for each ranked candidate.")
    available = ranked_error.numel()
    total = available if total_questions is None else total_questions
    if total < available or total <= 0:
        raise ValueError("The total must be positive and cover all candidate answers.")
    positions = torch.arange(1, available + 1, device=ranked_error.device)
    return positions / total, ranked_error.cumsum(dim=0) / positions


def empirical_aurc(ranked_error):
    return risk_coverage_curve(ranked_error)[1].mean()


def risk_at_matched_coverage(scores, errors, native_correct, native_wrong, **ranking):
    if scores.shape != errors.shape or errors.dtype != torch.bool or native_correct < 0 or native_wrong < 0:
        raise ValueError("Counts and candidate errors must match the common evaluation set.")
    k = native_correct + native_wrong
    if k > errors.numel():
        raise ValueError("The native answer count is larger than the candidate set.")
    if k == 0:
        return None
    ranked = rank_by_confidence(scores, **ranking)
    return errors[ranked[:k]].to(torch.float64).mean()


def answer_accuracy(errors):
    if errors.ndim != 1 or errors.dtype != torch.bool or not errors.numel():
        raise ValueError("Supply the error indicator for a nonempty common evaluation set.")
    return (~errors).to(torch.float64).mean()


def distinguishing_auroc(scores, errors):
    if scores.ndim != 1 or scores.shape != errors.shape or errors.dtype != torch.bool:
        raise ValueError("Provide one confidence score and one Boolean error flag per candidate.")
    return auroc(scores[~errors], scores[errors])


def behavioral_decomposition(before_correct, after):
    """Return equation (3)'s counts and equation (4)'s interior operating point."""
    if before_correct.ndim != 1 or not before_correct.numel() or before_correct.dtype != torch.bool:
        raise ValueError("Supply the baseline correctness indicator on a nonempty common set.")
    if before_correct.shape != after.shape or not ((after == 1) | (after == -1) | (after == 0)).all():
        raise ValueError("After outcomes must be 1 (correct), -1 (wrong) or 0 (abstained).")
    total = after.numel()
    initial_errors = int((~before_correct).sum())
    corrected = int((~before_correct & (after == 1)).sum())
    broken = int((before_correct & (after == -1)).sum())
    rejected_errors = int((~before_correct & (after == 0)).sum())
    accepted = int((after != 0).sum())
    rejected = total - accepted
    remaining_errors = initial_errors - (corrected - broken) - rejected_errors
    return {
        "remaining_errors": remaining_errors,
        "baseline_risk": initial_errors / total,
        "coverage": accepted / total,
        "risk": remaining_errors / accepted if accepted else None,
        "answering_gain": (corrected - broken) / accepted if accepted else None,
        "distinguishing_gain": rejected_errors / rejected if rejected else None,
    }


def vanilla_confidence(log_probabilities, answer_token_mask):
    if log_probabilities.shape != answer_token_mask.shape or answer_token_mask.dtype != torch.bool:
        raise ValueError("The Boolean mask must identify final-answer token positions.")
    count = answer_token_mask.sum(-1)
    if (count == 0).any():
        raise ValueError("A confidence score requires at least one final-answer token.")
    return torch.where(answer_token_mask, log_probabilities, 0).sum(-1) / count


def p_true(true_token_log_prob, false_token_log_prob):
    return (true_token_log_prob.sum(-1) - false_token_log_prob.sum(-1)).sigmoid()


def semantic_confidence(clusters):
    """Log confidence from semantic cluster frequencies, with negative labels for invalid samples."""
    if clusters.ndim != 1:
        raise ValueError("Provide one cluster label per sampled answer.")
    valid = clusters[clusters >= 0]
    if not valid.numel():
        raise ValueError("Semantic entropy requires a valid sampled answer.")
    counts = valid.unique(return_counts=True)[1]
    mass = counts.to(torch.float64) / valid.numel()
    return (mass * mass.log()).sum()


def logistic_probe(feature, center, scale, weight, bias):
    normalized = (feature - center) / torch.where(scale == 0, 1, scale)
    return (normalized @ weight + bias).sigmoid()
