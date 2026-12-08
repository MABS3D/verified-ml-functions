"""Gauge changes, controlled lifts, invariant readout and validation selection."""

import math

import torch


def chart_difference(expert, base):
    """Subtract checkpoints encoded in the same parameter chart."""
    if expert.shape != base.shape:
        raise ValueError("Parameter vectors must have the same chart shape.")
    return expert - base


def adapter_gauge(b, a, q):
    """Apply (B,A) ↦ (BQ,Q⁻¹A) with a batched linear solve."""
    return b @ q, torch.linalg.solve(q, a)


def factor_merge(b, a, gauges=None):
    """Average factors in the original or supplied common adapter chart."""
    if gauges is not None:
        b, a = adapter_gauge(b, a, gauges)
    return b.mean(dim=0) @ a.mean(dim=0)


def dense_merge(b, a, rank=None):
    merged = (b @ a).mean(dim=0)
    if rank is None:
        return merged
    if not 0 < rank <= min(merged.shape):
        raise ValueError("The chosen SVD rank must fit the dense update.")
    u, s, vh = torch.linalg.svd(merged, full_matrices=False)
    return u[:, :rank] * s[:rank].sqrt(), s[:rank, None].sqrt() * vh[:rank]


def relu_gauge(first, first_bias, second, permutation, positive_scale):
    """Change one ReLU channel chart with reciprocal scaling in the next layer."""
    width = first.shape[0]
    expected = torch.arange(width, device=first.device)
    if (
        permutation.dtype != torch.long or not torch.equal(permutation.sort().values, expected)
        or positive_scale.shape != (width,) or not (positive_scale > 0).all()
        or first_bias.shape != (width,) or second.shape[-1] != width
    ):
        raise ValueError("Provide a full permutation and one positive scale per hidden channel.")
    return (
        first[permutation] * positive_scale[:, None],
        first_bias[permutation] * positive_scale,
        second[:, permutation] / positive_scale,
    )


def clock_shift(order, *, device=None):
    if not isinstance(order, int) or order <= 0:
        raise ValueError("The primitive phase order must be a positive integer.")
    basis = torch.arange(order, device=device)
    angle = 2 * math.pi * basis.to(torch.float64) / order
    clock = torch.polar(torch.ones_like(angle), angle).diag()
    shift = torch.eye(order, dtype=torch.complex128, device=device).roll(1, dims=0)
    return clock, shift


def weyl_operator(order, x, y, *, device=None):
    """Use S^x C^y, whose multiplier is ζ^(y ⋅ x')."""
    x, y = tuple(x), tuple(y)
    if not x or len(x) != len(y):
        raise ValueError("Use one or more matching shift and clock coordinates.")
    clock, shift = clock_shift(order, device=device)
    operator = clock.new_ones((1, 1))
    for xi, yi in zip(x, y):
        next_factor = torch.linalg.matrix_power(shift, xi % order) @ torch.linalg.matrix_power(clock, yi % order)
        operator = torch.kron(operator, next_factor.contiguous())
    return operator


def rank_admissible(rank, *, index=None, lower_bound=None):
    if index is not None and lower_bound is not None:
        raise ValueError("Supply an exact index or a necessary lower bound.")
    if index is not None:
        if index <= 0:
            raise ValueError("A certified index must be positive.")
        return rank > 0 and rank % index == 0
    return lower_bound is not None and rank > 0 and rank >= lower_bound


def realized_rank_index(ranks):
    """Evaluate the gcd of a supplied complete family of realized ranks."""
    ranks = tuple(ranks)
    if any(not isinstance(rank, int) or rank < 0 for rank in ranks):
        raise ValueError("Realized ranks must be natural numbers.")
    return math.gcd(*ranks)


def tested_lift_threshold(ranks, passes):
    """Return the smallest rank passing the implemented test, or None."""
    return next((rank for rank in sorted(set(ranks)) if rank > 0 and passes(rank)), None)


def invariant_readout(pool, generators, tolerance):
    if tolerance < 0:
        raise ValueError("The readout tolerance must be nonnegative.")
    return all(float(torch.linalg.matrix_norm(pool @ g - pool, ord="fro")) <= tolerance for g in generators)


def branch_average(values, *, dim=-2):
    if not values.shape[dim]:
        raise ValueError("The branch set must be nonempty.")
    return values.mean(dim=dim)


def greedy_soup(checkpoints, validation_risk):
    """Start at the best singleton and keep each trial with non-increasing validation loss."""
    if checkpoints.ndim == 0 or not checkpoints.shape[0]:
        raise ValueError("Provide at least one checkpoint in a shared parameter chart.")
    singleton = [float(validation_risk(x)) for x in checkpoints]
    if not all(math.isfinite(x) for x in singleton):
        raise ValueError("Singleton validation losses must be finite.")
    order = sorted(range(len(singleton)), key=singleton.__getitem__)
    chosen = [order[0]]
    risk = singleton[chosen[0]]
    model = checkpoints[chosen[0]]
    for i in order[1:]:
        candidate = checkpoints[chosen + [i]].mean(dim=0)
        candidate_risk = float(validation_risk(candidate))
        if candidate_risk <= risk:
            chosen.append(i)
            model, risk = candidate, candidate_risk
    return tuple(chosen), model, risk


def uniform_risk_error(population, empirical):
    """Maximum absolute calibration error over the evaluated predictor family."""
    if population.shape != empirical.shape or not population.numel():
        raise ValueError("Provide population and empirical risks for the same finite family.")
    return (population - empirical).abs().max()


def validation_risk_upper_bound(best_population_risk, epsilon):
    return best_population_risk + 2 * epsilon


def rejected_soup_lower_bound(current_population_risk, epsilon, *, margin=0.0):
    return current_population_risk + margin - 2 * epsilon


def choose_validation_candidate(base, synchronized, projective, branches, validation_risk):
    """Require four projective or three nonabelian checks before validation selection."""
    admitted = [*base, *synchronized]
    for bank, required in ((projective, 4), (branches, 3)):
        for value, passed in bank:
            if len(passed) != required:
                raise ValueError("Provide every check required by the candidate's branch.")
            if all(passed):
                admitted.append(value)
    if not admitted:
        return None
    risks = [float(validation_risk(value)) for value in admitted]
    if not all(math.isfinite(risk) for risk in risks):
        raise ValueError("Admitted predictors require finite validation losses.")
    return admitted[min(range(len(admitted)), key=risks.__getitem__)]


def determination_score(measured, predicted):
    if measured.shape != predicted.shape or not measured.numel():
        raise ValueError("Provide aligned, nonempty holdout observations and predictions.")
    residual = (measured - predicted).square().sum()
    total = (measured - measured.mean()).square().sum()
    return 1 - residual / total if total > 0 else None
