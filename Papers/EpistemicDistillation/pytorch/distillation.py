"""Online stochastic distillation and bias/variance proxies over token laws."""

import torch
from torch.nn import functional as F

from Papers.HRMerge.pytorch.diagnostics import spearman
from Papers.ScalingPastMemorization.pytorch.scaling import auroc
from Papers.Shared.pytorch.uncertainty import kl, member_mean, mutual_information, weighted_mixture


def target_bound(teachers, draft_mean, weights=None):
    mean = weighted_mixture(teachers, weights)
    return mutual_information(teachers, weights), kl(mean, draft_mean), member_mean(kl(teachers, draft_mean), weights)


def bias_variance(draft, teacher_mean):
    mean = weighted_mixture(draft)
    variance = mutual_information(draft)
    bias = kl(mean, teacher_mean)
    return variance, bias, variance + bias


def osd_loss(teacher_logits, student_logits, *, mask=None):
    """Average teacher-to-student KL over teacher samples and observed positions."""
    if teacher_logits.shape[1:] != student_logits.shape or not teacher_logits.shape[0]:
        raise ValueError("Teachers must have a leading sample axis and matching student logits.")
    teacher_log = teacher_logits.detach().log_softmax(dim=-1)
    student_log = student_logits.log_softmax(dim=-1)
    loss = F.kl_div(student_log.expand_as(teacher_log), teacher_log, log_target=True,
                    reduction="none").sum(dim=-1).mean(dim=0)
    if mask is not None:
        if mask.dtype != torch.bool or mask.shape != loss.shape or not mask.any():
            raise ValueError("Select at least one valid token position.")
        loss = loss[mask]
    return loss.mean()


def low_rank_perturbation(base, b, a, scale=1.0):
    return base + scale * (b @ a)


def group_drafts(drafts):
    """Average draft probabilities independently within each imitated target group."""
    if drafts.ndim < 3 or not drafts.shape[0] or not drafts.shape[1]:
        raise ValueError("Provide nonempty group and member axes.")
    return drafts.mean(dim=1)


def partition_eu(drafts):
    """Appendix B.6: pool the S by M independently trained drafts before computing EU."""
    if drafts.ndim < 3 or not drafts.shape[0] or not drafts.shape[1]:
        raise ValueError("Provide nonempty partition and member axes.")
    return mutual_information(drafts.flatten(0, 1))


def inference_cost(draft_passes, draft_size, proxy_passes, proxy_size, baseline=None):
    if min(draft_passes, draft_size, proxy_passes, proxy_size) < 0:
        raise ValueError("Pass counts and parameter counts must be nonnegative.")
    cost = draft_passes * draft_size + proxy_passes * proxy_size
    if baseline is None:
        return cost
    if baseline <= 0:
        raise ValueError("The reference inference cost must be positive.")
    return cost / baseline


def concordance(estimate, truth):
    """Lin's concordance coefficient on the two paired uncertainty vectors."""
    if estimate.ndim != 1 or estimate.shape != truth.shape or not estimate.numel():
        raise ValueError("Supply paired estimates and reference values.")
    center, reference = estimate.mean(), truth.mean()
    x, y = estimate - center, truth - reference
    bottom = x.square().mean() + y.square().mean() + (center - reference).square()
    if bottom == 0:
        raise ValueError("Concordance requires a nonzero denominator.")
    return 2 * (x * y).mean() / bottom


def fidelity(estimate, truth):
    if estimate.ndim != 1 or estimate.shape != truth.shape or estimate.numel() < 2:
        raise ValueError("Provide paired scalar estimates for at least two observations.")
    return (estimate - truth).square().mean().sqrt(), spearman(estimate, truth)


def sequence_uncertainty(token_uncertainty, mask, *, reduction="mean"):
    if mask.dtype != torch.bool or mask.shape != token_uncertainty.shape or not mask.any(dim=-1).all():
        raise ValueError("Provide at least one observed token per sequence.")
    total = token_uncertainty.masked_fill(~mask, 0).sum(dim=-1)
    if reduction == "sum":
        return total
    if reduction != "mean":
        raise ValueError("Sequence reduction must be mean or sum.")
    return total / mask.sum(dim=-1)


def calibrated_error(score, weight, bias):
    return (weight * score + bias).sigmoid()


def fit_calibration(score, incorrect, *, steps=50):
    """Fit the two logistic coefficients on the held-out calibration split."""
    if score.ndim != 1 or incorrect.shape != score.shape or not score.numel() or steps < 1:
        raise ValueError("Supply one calibration label per sequence.")
    design = torch.stack((score.detach(), torch.ones_like(score)), dim=-1)
    y = incorrect.to(design)
    coefficients = design.new_zeros(2).requires_grad_()
    optimizer = torch.optim.LBFGS([coefficients], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(design @ coefficients, y)
        loss.backward()
        return loss

    optimizer.step(closure)
    return tuple(coefficients.detach().unbind())


def hallucination_metrics(probability, incorrect, *, bins=10):
    if (probability.ndim != 1 or incorrect.shape != probability.shape or incorrect.dtype != torch.bool
            or not incorrect.any() or incorrect.all() or bins < 1 or not ((0 <= probability) & (probability <= 1)).all()):
        raise ValueError("Supply both classes and probabilities in [0,1].")
    group = (probability * bins).long().clamp_max(bins - 1)
    residual = probability - incorrect.to(probability)
    error = probability.new_zeros(bins).scatter_add_(0, group, residual).abs().sum() / probability.numel()
    return auroc(probability[incorrect], probability[~incorrect]), error, residual.square().mean()
