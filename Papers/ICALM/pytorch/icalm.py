"""Two-stage selective QA metrics and finite-grid confidence calibration."""

import math

import torch


PUBLISHED_GRID = tuple(i / 100 for i in range(101))
PUBLISHED_DELTA = 0.05


def eventual_candidate(surfaced, first_correct, first_confidence, forced_correct, forced_confidence):
    if (
        surfaced.dtype != torch.bool or first_correct.dtype != torch.bool or forced_correct.dtype != torch.bool
        or any(x.shape != surfaced.shape for x in (first_correct, first_confidence, forced_correct, forced_confidence))
    ):
        raise ValueError("Provide aligned first-stage and forced-answer correctness and confidence.")
    return (
        torch.where(surfaced, first_correct, forced_correct),
        torch.where(surfaced, first_confidence, forced_confidence),
    )


def selective_metrics(surfaced, correct):
    if (
        surfaced.dtype != torch.bool or correct.dtype != torch.bool
        or surfaced.shape != correct.shape or not surfaced.numel()
    ):
        raise ValueError("The stage-one and eventual-correctness indicators must be Boolean and aligned.")
    wrong = ~correct
    accepted = int(surfaced.sum())
    errors = int(wrong.sum())
    eventual_correct = correct.numel() - errors
    captured = int((~surfaced & wrong).sum()) / errors if errors else None
    retained = int((surfaced & correct).sum()) / eventual_correct if eventual_correct else None
    return {
        "coverage": accepted / correct.numel(),
        "far_answered": int((surfaced & wrong).sum()) / accepted if accepted else None,
        "far_overall": errors / correct.numel(),
        "error_capture": captured,
        "correct_retention": retained,
        "informedness": captured + retained - 1 if captured is not None and retained is not None else None,
    }


def total_reward(surfaced, correct, reward_correct, penalty_wrong, reward_abstain):
    return torch.where(surfaced, torch.where(correct, reward_correct, -penalty_wrong), reward_abstain).sum()


def coverage_matched_mask(surfaced, scores):
    """Keep the same number of answers, breaking ties in candidate input order."""
    if surfaced.ndim != 1 or surfaced.shape != scores.shape or surfaced.dtype != torch.bool:
        raise ValueError("Supply one first-stage indicator and confidence score per candidate.")
    keep = scores.argsort(descending=True, stable=True)[:int(surfaced.sum())]
    return torch.zeros_like(surfaced).scatter_(0, keep, True)


def _calibration_inputs(confidence, correct):
    if (
        confidence.ndim != 1 or confidence.shape != correct.shape or not confidence.numel()
        or correct.dtype != torch.bool or not confidence.is_floating_point()
        or not ((confidence >= 0) & (confidence <= 1)).all()
    ):
        raise ValueError("Supply a nonempty vector of probabilities and aligned Boolean correctness.")
    return correct.to(confidence)


def brier_score(confidence, correct):
    return (confidence - _calibration_inputs(confidence, correct)).square().mean()


def expected_calibration_error(confidence, correct, bins=10):
    labels = _calibration_inputs(confidence, correct)
    if bins <= 0:
        raise ValueError("Use a positive number of equal-width bins.")
    edges = torch.arange(1, bins, device=confidence.device, dtype=confidence.dtype) / bins
    bin_id = torch.bucketize(confidence.contiguous(), edges, right=True)
    by_bin = confidence.new_zeros(bins)
    by_bin.scatter_add_(0, bin_id, labels - confidence)
    return by_bin.abs().sum() / labels.numel()


def geometric_answer_probability(token_log_probabilities):
    if token_log_probabilities.ndim == 0 or token_log_probabilities.shape[-1] == 0:
        raise ValueError("There must be at least one final-answer token.")
    return token_log_probabilities.mean(-1).exp()


def calibration_counts(uncertainty, errors, grid=PUBLISHED_GRID):
    """Count all accepted rows, including ties at each uncertainty cutoff."""
    if (
        uncertainty.ndim != 1 or uncertainty.shape != errors.shape or errors.dtype != torch.bool
        or not uncertainty.is_floating_point() or not ((uncertainty >= 0) & (uncertainty <= 1)).all()
    ):
        raise ValueError("Supply an uncertainty vector in [0, 1] and aligned Boolean errors.")
    queries = torch.as_tensor(grid, device=uncertainty.device, dtype=uncertainty.dtype)
    if (
        queries.ndim != 1 or not queries.numel()
        or not ((queries >= 0) & (queries <= 1)).all()
        or not (queries[1:] > queries[:-1]).all()
    ):
        raise ValueError("The prespecified grid must be nonempty and strictly increasing in [0, 1].")
    values, order = uncertainty.sort()
    size = torch.searchsorted(values.contiguous(), queries.contiguous(), right=True)
    errors_prefix = torch.cat((size.new_zeros(1), errors[order].cumsum(0)))
    return size, errors_prefix[size]


def cumulative_far(size, wrong):
    return wrong / size.clamp_min(1)


def _log_binomial_terms(size, wrong):
    j = torch.arange(wrong + 1, dtype=torch.float64)
    coefficients = math.lgamma(size + 1) - (j + 1).lgamma() - (size - j + 1).lgamma()
    return j, coefficients


def _log_tail_interior(size, probability, terms):
    j, coefficients = terms
    return min(0.0, float(torch.logsumexp(
        coefficients + j * math.log(probability) + (size - j) * math.log1p(-probability), dim=0
    )))


def _validate_binomial(size, wrong, value):
    if not 0 <= wrong <= size or not 0 <= value <= 1:
        raise ValueError("Require counts 0 <= wrong <= size and a probability in [0, 1].")


def binomial_pvalue(size, wrong, target):
    _validate_binomial(size, wrong, target)
    if wrong == size or target == 0:
        return 1.0
    if target == 1:
        return 0.0
    return math.exp(_log_tail_interior(size, target, _log_binomial_terms(size, wrong)))


def clopper_pearson_upper(size, wrong, alpha):
    """Numerical inversion of the lower binomial tail for the one-sided upper bound."""
    _validate_binomial(size, wrong, alpha)
    if not 0 < alpha < 1:
        raise ValueError("The one-sided significance level must lie strictly between zero and one.")
    if wrong == size:
        return 1.0
    terms = _log_binomial_terms(size, wrong)
    log_alpha = math.log(alpha)
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        if p == lo or p == hi:
            break
        if _log_tail_interior(size, p, terms) <= log_alpha:
            hi = p
        else:
            lo = p
    return hi


def _selection_inputs(uncertainty, errors, grid, target, delta):
    if not 0 <= target <= 1 or not 0 < delta < 1:
        raise ValueError("Require a target in [0, 1] and a failure budget in (0, 1).")
    thresholds = tuple(grid)
    size, wrong = calibration_counts(uncertainty, errors, thresholds)
    return thresholds, size.tolist(), wrong.tolist()


def bonferroni_threshold(uncertainty, errors, target, *, grid=PUBLISHED_GRID, delta=PUBLISHED_DELTA):
    thresholds, size, wrong = _selection_inputs(uncertainty, errors, grid, target, delta)
    level = delta / len(thresholds)
    cache = {}
    for i in range(len(thresholds) - 1, -1, -1):
        key = (size[i], wrong[i])
        if key not in cache:
            cache[key] = clopper_pearson_upper(*key, level)
        if cache[key] <= target:
            return thresholds[i]
    return None


def multistart_threshold(uncertainty, errors, target, starts, *, grid=PUBLISHED_GRID, delta=PUBLISHED_DELTA):
    """Fixed-sequence p-value tests along forward paths from prespecified zero-based starts."""
    thresholds, size, wrong = _selection_inputs(uncertainty, errors, grid, target, delta)
    starts = tuple(starts)
    if (
        not starts or len(set(starts)) != len(starts)
        or any(not isinstance(i, int) or not 0 <= i < len(thresholds) for i in starts)
    ):
        raise ValueError("Provide distinct prespecified starting indices into the grid.")
    level = delta / len(starts)
    p_values = {}
    best = None
    for start in starts:
        for i in range(start, len(thresholds)):
            if i not in p_values:
                p_values[i] = binomial_pvalue(size[i], wrong[i], target)
            if p_values[i] > level:
                break
            best = i if best is None else max(i, best)
    return None if best is None else thresholds[best]


def deployment_mask(confidence, uncertainty_threshold):
    if uncertainty_threshold is None:
        return torch.zeros_like(confidence, dtype=torch.bool)
    return confidence >= 1 - uncertainty_threshold
