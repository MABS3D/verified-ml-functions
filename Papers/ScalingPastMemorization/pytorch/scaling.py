"""Next-token probability gain, scaling laws and cutoff regression kernels."""

import math

import torch


def target_probabilities(logits, tokens):
    """Align the score at each position with the following observed token."""
    if logits.ndim < 2 or logits.shape[:-1] != tokens.shape or tokens.shape[-1] < 2:
        raise ValueError("Provide token-aligned logits for texts of at least two tokens.")
    return logits[..., :-1, :].softmax(-1).gather(-1, tokens[..., 1:, None]).squeeze(-1)


def expected_accuracy(probability, mask=None):
    """Equation (1) on aligned target probabilities, in percentage points."""
    if probability.ndim == 0 or probability.shape[-1] == 0:
        raise ValueError("At least one next-token probability is needed per row.")
    if mask is None:
        return 100 * probability.mean(dim=-1)
    if mask.dtype != torch.bool or mask.shape != probability.shape:
        raise ValueError("The mask must be Boolean and match the scored positions.")
    count = mask.sum(dim=-1)
    if (count == 0).any():
        raise ValueError("Each row must contain at least one eligible token.")
    return 100 * torch.where(mask, probability, 0).sum(dim=-1) / count


def least_significant_mask(positions, eligible_by_numeral, *, device=None):
    """Select the final eligible position in each supplied numeral span."""
    result = torch.zeros(positions, dtype=torch.bool, device=device)
    for eligible in eligible_by_numeral:
        if eligible:
            index = eligible[-1]
            if not 0 <= index < positions:
                raise ValueError("A final eligible position lies outside the token sequence.")
            result[index] = True
    return result


def probability_gain(treatment, control, zero_exposure):
    """Equation (2), allowing a different zero-exposure set at each checkpoint."""
    if treatment.shape != control.shape or treatment.ndim not in (1, 2):
        raise ValueError("Provide matching passage or passage-by-checkpoint scores.")
    if zero_exposure.dtype != torch.bool:
        raise ValueError("The zero-exposure mask must be Boolean.")
    if treatment.ndim == 2 and zero_exposure.shape == treatment.shape[:1]:
        zero_exposure = zero_exposure[:, None].expand_as(treatment)
    if zero_exposure.shape != treatment.shape or not zero_exposure.any(dim=0).all():
        raise ValueError("Every checkpoint needs documented zero-exposure passages.")
    gap = treatment - control
    baseline = torch.where(zero_exposure, gap, 0).sum(dim=0) / zero_exposure.sum(dim=0)
    return gap - baseline


def min_k_log_score(log_probabilities, k):
    if log_probabilities.ndim == 0 or not 1 <= k <= log_probabilities.shape[-1]:
        raise ValueError("The requested Min-K count must fit the passage.")
    return log_probabilities.topk(k, dim=-1, largest=False).values.mean(dim=-1)


def auroc(positive, negative):
    if positive.ndim != 1 or negative.ndim != 1 or not positive.numel() or not negative.numel():
        raise ValueError("AUROC requires nonempty one-dimensional positive and negative scores.")
    sorted_negative = negative.sort().values.contiguous()
    positive = positive.contiguous()
    left = torch.searchsorted(sorted_negative, positive, right=False)
    right = torch.searchsorted(sorted_negative, positive, right=True)
    return ((left + right).to(positive.dtype) / (2 * negative.numel())).mean()


def power_law(amplitude, size, volume, exposures, lag, *, alpha, delta, beta, gamma):
    return amplitude * size ** alpha * volume ** delta * exposures ** beta * (1 + lag) ** gamma


def membership_probability(log_amplitude, size, volume, exposures, lag, **exponents):
    odds = power_law(math.exp(log_amplitude), size, volume, exposures, lag, **exponents)
    return odds / (1 + odds)


def lag_change_percent(before, after, exponent):
    return 100 * (((1 + after) / (1 + before)) ** exponent - 1)


def training_ratio(tokens, active_parameters):
    return tokens / active_parameters


def centered_log_ratio(tokens, active_parameters, switchers, weights=None):
    if not (tokens.ndim == 1 and tokens.shape == active_parameters.shape == switchers.shape):
        raise ValueError("Provide one token count, active count and switcher indicator per row.")
    if (
        switchers.dtype != torch.bool or not switchers.any()
        or (tokens <= 0).any() or (active_parameters <= 0).any()
    ):
        raise ValueError("Centering requires positive sizes and at least one switching checkpoint.")
    if weights is None:
        weights = torch.ones_like(tokens)
    if weights.shape != tokens.shape or (weights < 0).any() or weights[switchers].sum() <= 0:
        raise ValueError("The switcher weights must have positive mass.")
    ratio = (tokens / active_parameters).log2()
    center = (ratio[switchers] * weights[switchers]).sum() / weights[switchers].sum()
    return ratio - center


def before_after(accuracy, post):
    if accuracy.ndim != 1 or accuracy.shape != post.shape or post.dtype != torch.bool:
        raise ValueError("Provide a score and a Boolean cohort period per observation.")
    if not post.any() or post.all():
        raise ValueError("The contrast requires both before and after observations.")
    return accuracy[post].mean() - accuracy[~post].mean()


def staggered_prediction(cohort_firm_month, cohort_firm_checkpoint, switching, post, beta,
                         *, centered_ratio=0, scale_interaction=0, residual=0):
    treated_post = switching.to(torch.bool) & post.to(torch.bool)
    return (
        cohort_firm_month + cohort_firm_checkpoint
        + treated_post * (beta + scale_interaction * centered_ratio) + residual
    )


def offset_doublings(beta, theta):
    if theta == 0:
        raise ValueError("The linear interaction must have a nonzero slope.")
    return -beta / theta


def _cluster_meat(design, residual, labels):
    groups, membership = torch.unique(labels, dim=0, return_inverse=True)
    scores = design.new_zeros((groups.shape[0], design.shape[1]))
    scores.index_add_(0, membership, design * residual[:, None])
    return scores.mT @ scores


def cluster_covariance(design, residual, checkpoints, firms=None):
    """Cluster sandwich without a finite-sample correction."""
    if design.ndim != 2 or residual.shape != (design.shape[0],) or checkpoints.shape != residual.shape:
        raise ValueError("Design rows, residuals and checkpoint identifiers must align.")
    meat = _cluster_meat(design, residual, checkpoints)
    if firms is not None:
        if firms.shape != checkpoints.shape:
            raise ValueError("One firm identifier is required per row.")
        intersection = torch.stack((checkpoints, firms), dim=1)
        meat = meat + _cluster_meat(design, residual, firms) - _cluster_meat(
            design, residual, intersection
        )
    bread = torch.linalg.pinv(design.mT @ design, hermitian=True)
    return bread @ meat @ bread.mT


def compute_equivalent_tokens(flops, active_parameters):
    return flops / (6 * active_parameters)
