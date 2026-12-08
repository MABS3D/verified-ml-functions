"""Paired inference, transfer bounds, and the task-level HR-Merge diagnostics."""

import math

import torch


def paired_difference(base, candidate, labels):
    if base.shape != candidate.shape or base.shape != labels.shape:
        raise ValueError("predictions and labels must align")
    return (candidate == labels).to(torch.float64) - (base == labels).to(torch.float64)


def empirical_disagreement(base, candidate):
    if base.shape != candidate.shape or base.numel() == 0:
        raise ValueError("predictions must align and include at least one example")
    return (base != candidate).to(torch.float64).mean()


def confidence_log(candidates, delta):
    if candidates < 1 or not 0 < delta < 1:
        raise ValueError("the candidate count must be positive and delta must be in (0, 1)")
    return math.log(2 * candidates / delta)


def _penalty(n, variance_or_rate, log_factor, denominator):
    if n < 2 or not (math.isfinite(variance_or_rate) and variance_or_rate >= 0):
        raise ValueError("provide at least two samples and a finite nonnegative variance or rate")
    if not math.isfinite(log_factor) or log_factor < 0:
        raise ValueError("the log factor must be finite and nonnegative")
    return math.sqrt(2 * variance_or_rate * log_factor / denominator) + 14 * log_factor / (3 * (n - 1))


def bernstein_penalty(n, empirical_variance, log_factor):
    return _penalty(n, empirical_variance, log_factor, n)


def transfer_slack(n, prediction_disagreement, log_factor):
    if prediction_disagreement > 1:
        raise ValueError("prediction disagreement must be a fraction in [0, 1]")
    return _penalty(n, prediction_disagreement, log_factor, n - 1)


def discordant_counts(base_correct, candidate_correct):
    if base_correct.shape != candidate_correct.shape:
        raise ValueError("paired correctness indicators must align")
    base, candidate = base_correct.bool(), candidate_correct.bool()
    return int((candidate & ~base).sum()), int((base & ~candidate).sum())


def exact_two_sided_binomial(wins, losses):
    """Exact McNemar p-value, also usable on the signs of paired changes."""
    if min(wins, losses) < 0:
        raise ValueError("counts must be nonnegative")
    total = wins + losses
    coefficient = tail = 1
    for k in range(1, min(wins, losses) + 1):
        coefficient = coefficient * (total - k + 1) // k
        tail += coefficient
    return min(1., (2 * tail) / (1 << total))


def stratified_interval(paired_tasks, expert, critical_value=1.959963984540054):
    """Equal task weights, independent within-task sample-mean variances."""
    paired_tasks = tuple(paired_tasks)
    expert = torch.as_tensor(expert, dtype=torch.float64)
    if not paired_tasks or expert.shape != (len(paired_tasks),) or (expert <= 0).any():
        raise ValueError("provide one positive expert accuracy for each task")
    differences = [torch.as_tensor(task, dtype=expert.dtype, device=expert.device).flatten()
                   for task in paired_tasks]
    if any(task.numel() < 2 for task in differences):
        raise ValueError("each task needs at least two paired samples")
    means = torch.stack([task.mean() for task in differences])
    variances = torch.stack([task.var(unbiased=True) / task.numel() for task in differences])
    point = (means / expert).mean()
    radius = critical_value * (variances / expert.square()).sum().sqrt() / len(differences)
    return point, point - radius, point + radius


def bottom_quartile(accuracies):
    if accuracies.ndim != 1 or accuracies.numel() == 0:
        raise ValueError("expected a nonempty accuracy vector")
    count = (accuracies.numel() + 3) // 4
    return accuracies.sort().values[:count].mean()


def recoverability(expert, base, patched):
    return (patched - base) / (expert - base)


def recovery_to_damage(interference):
    if interference.ndim != 2 or interference.shape[0] != interference.shape[1] or interference.shape[0] < 2:
        raise ValueError("provide a square interference matrix for at least two tasks")
    diagonal = interference.diagonal()
    cross_damage = (diagonal - interference.sum(dim=1)) / (interference.shape[0] - 1)
    return diagonal / cross_damage


def _midranks(values):
    other, current = values[None, :], values[:, None]
    return (other < current).sum(dim=-1).to(torch.float64) + ((other == current).sum(dim=-1) + 1) / 2


def spearman(x, y):
    if x.ndim != 1 or x.shape != y.shape or x.numel() < 2:
        raise ValueError("correlation needs paired one-dimensional observations")
    x, y = _midranks(x), _midranks(y)
    x, y = x - x.mean(), y - y.mean()
    norm = (x.square().sum() * y.square().sum()).sqrt()
    if norm == 0:
        raise ValueError("rank correlation is undefined for a constant sequence")
    return (x * y).sum() / norm


def spearman_permutation_p(x, y, permutations):
    cutoff = spearman(x, y).abs()
    extreme = total = 0
    for perm in permutations:
        shuffled = y[torch.as_tensor(perm, dtype=torch.long, device=y.device)]
        extreme += int(spearman(x, shuffled).abs() >= cutoff)
        total += 1
    if not total:
        raise ValueError("provide at least one permutation")
    return extreme / total
