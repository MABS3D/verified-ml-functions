"""Sparse polynomial chaos, Sobol and Shapley effects, and decision value."""

from dataclasses import dataclass
from itertools import combinations, islice
import math

import torch
from torch.nn import functional as F


def additive_log_ratio(policy):
    if policy.shape[-1] < 2 or not (policy > 0).all():
        raise ValueError("Log ratios require at least two strictly positive actions.")
    log = policy.log()
    return log[..., :-1] - log[..., -1:]


def inverse_log_ratio(values):
    return F.pad(values, (0, 1)).softmax(dim=-1)


def trajectory_balance(log_partition, log_reward, log_forward, log_backward, *, valid=None):
    if log_forward.shape != log_backward.shape:
        raise ValueError("Align forward and backward probabilities along the path.")
    difference = log_forward - log_backward
    if valid is not None:
        if valid.shape != difference.shape or valid.dtype != torch.bool:
            raise ValueError("Supply the observed edges as a Boolean mask.")
        difference = difference.masked_fill(~valid, 0)
    return (log_partition - log_reward + difference.sum(dim=-1)).square()


def subtrajectory_balance(log_flow, log_forward, log_backward):
    """Return all proper subtrajectory losses, excluding zero-length segments."""
    if log_flow.shape[-1] != log_forward.shape[-1] + 1 or log_flow.shape[:-1] != log_forward.shape[:-1]:
        raise ValueError("Supply one flow for each state along the path.")
    if log_forward.shape != log_backward.shape:
        raise ValueError("Align both directions on the same path.")
    cumulative = F.pad((log_forward - log_backward).cumsum(-1), (1, 0))
    shifted = log_flow - cumulative
    i, j = torch.triu_indices(shifted.shape[-1], shifted.shape[-1], offset=1, device=shifted.device)
    return (shifted[..., i] - shifted[..., j]).square()


def hyperbolic_indices(dimensions, degree, q=0.7, *, device=None):
    if dimensions < 1 or degree < 0 or not 0 < q <= 1:
        raise ValueError("Provide positive dimension and exponent and nonnegative degree.")
    powers = tuple(i ** q for i in range(degree + 1))

    def extend(prefix, used):
        if len(prefix) == dimensions:
            yield prefix
            return
        for i, power in enumerate(powers):
            if used + power > degree**q + 1e-12:
                break
            yield from extend((*prefix, i), used + power)

    return torch.tensor(tuple(extend((), 0.0)), dtype=torch.long, device=device)


def hermite_coefficients(degree, prototype):
    """Return normalized probabilists' Hermite polynomials in the power basis."""
    result = prototype.new_zeros((degree + 1, degree + 1))
    result[0, 0] = 1
    if degree > 0:
        result[1, 1] = 1
    for k in range(1, degree):
        result[k + 1, 1:] = result[k, :-1] / math.sqrt(k + 1)
        result[k + 1] -= math.sqrt(k / (k + 1)) * result[k - 1]
    return result


def marginal_polynomials(samples, degree, *, condition_limit=1e8):
    """Build orthonormal power coefficients from moment matrices and mark fallbacks."""
    if samples.ndim != 2 or not samples.numel() or not 0 <= degree <= 4 or condition_limit < 1:
        raise ValueError("Provide a sample by latent matrix and a univariate degree from zero to four.")
    powers = torch.arange(degree + 1, device=samples.device)
    monomials = samples[..., None].pow(powers).transpose(0, 1)
    moment = monomials.mT @ monomials / len(samples)
    factor, info = torch.linalg.cholesky_ex(moment)
    condition = torch.linalg.cond(moment)
    usable = (info == 0) & condition.isfinite() & (condition <= condition_limit)
    basis = hermite_coefficients(degree, samples).expand(samples.shape[1], -1, -1).clone()
    eye = torch.eye(degree + 1, dtype=samples.dtype, device=samples.device)
    if usable.any():
        basis[usable] = torch.linalg.solve_triangular(factor[usable], eye.expand(int(usable.sum()), -1, -1), upper=False)
    return basis, usable


def polynomial_design(samples, coefficients, indices):
    if samples.ndim != 2 or coefficients.ndim != 3 or indices.ndim != 2 or indices.shape[1] != samples.shape[1]:
        raise ValueError("Match each latent axis to a basis and each term to a multi-index.")
    powers = torch.arange(coefficients.shape[-1], device=samples.device)
    univariate = torch.einsum("ndp,dqp->ndq", samples[..., None].pow(powers), coefficients)
    addresses = indices.T.unsqueeze(0).expand(len(samples), -1, -1)
    return univariate.gather(-1, addresses).prod(dim=1)


def corrected_loo(residual, leverage, parameters, gram_inverse_trace):
    """Apply the PRESS and model-size correction to fitted residuals."""
    if residual.shape != leverage.shape or residual.ndim != 1 or len(residual) <= parameters:
        raise ValueError("The number of observations must exceed the active basis size.")
    if not (leverage < 1).all():
        return residual.new_tensor(torch.inf)
    correction = (1 + gram_inverse_trace) / (1 - parameters / len(residual))
    return (residual / (1 - leverage)).square().mean() * correction


@dataclass(frozen=True)
class SparseFit:
    coefficients: torch.Tensor
    active: tuple[int, ...]
    loo: torch.Tensor


def sparse_fit(design, observed, *, max_terms=12, variance_floor=1e-14):
    """Fit the OMP path and choose its active subset by corrected LOO."""
    if (design.ndim != 2 or not design.numel() or not torch.allclose(design[:, 0], torch.ones_like(design[:, 0]))
            or observed.shape != design.shape[:1] or len(design) < 2 or max_terms < 1):
        raise ValueError("Start the design with a constant column and supply aligned observations.")
    limit = min(max_terms, design.shape[1], len(design) - 1)
    active = [0]
    var = observed.var(correction=0)
    if var <= variance_floor:
        weights = observed.new_zeros(design.shape[1])
        weights[0] = observed.mean()
        return SparseFit(weights, (0,), observed.new_zeros(()))
    norms = torch.linalg.vector_norm(design, dim=0).clamp_min(torch.finfo(design.dtype).tiny)
    best = None
    for _ in range(limit):
        current = design[:, active]
        inverse = torch.linalg.pinv(current)
        if int(torch.linalg.matrix_rank(current)) < len(active):
            break
        coefficients = inverse @ observed
        residual = observed - current @ coefficients
        leverages = (current * inverse.T).sum(dim=-1)
        error = corrected_loo(residual, leverages, len(active), inverse.square().sum()) / var
        if best is None or error < best.loo:
            weights = coefficients.new_zeros(design.shape[1])
            weights[active] = coefficients
            best = SparseFit(weights, tuple(active), error)
        score = (design.T @ residual).abs() / norms
        score[active] = -1
        if score.max() <= torch.finfo(design.dtype).eps:
            break
        active.append(int(score.argmax()))
    return best


def fit_policy_surrogate(design, policy, *, max_terms=12):
    """Fit one sparse expansion per non-reference action in the ALR basis."""
    if policy.ndim != 2 or policy.shape[0] != design.shape[0] or policy.shape[1] < 2:
        raise ValueError("Provide a policy vector of at least two actions per design row.")
    if not torch.allclose(policy.sum(dim=1), torch.ones_like(policy[:, 0])):
        raise ValueError("Each policy vector must sum to one.")
    fits = [sparse_fit(design, column, max_terms=max_terms) for column in additive_log_ratio(policy).mT]
    return torch.stack([fit.coefficients for fit in fits]), torch.stack([fit.loo for fit in fits])


def predict_policy_surrogate(design, coefficients):
    return inverse_log_ratio(design @ coefficients.mT)


def design_coherence(design):
    """Maximum absolute column-normalized Gram entry outside its diagonal."""
    norms = torch.linalg.vector_norm(design, dim=0)
    if not design.numel() or (norms == 0).any():
        raise ValueError("Every design column must have positive norm.")
    columns = design / norms
    gram = columns.T @ columns
    return (gram - torch.diag(gram.diagonal())).abs().amax()


def restricted_isometry_constant(design, order):
    """Exact finite-design RIP constant over all supports of the requested order."""
    if design.ndim != 2 or not design.shape[0] or not isinstance(order, int) or not 1 <= order <= design.shape[1]:
        raise ValueError("Supply a finite design and a support order within its number of columns.")
    gram = design.mT @ design / len(design)
    remaining = combinations(range(design.shape[1]), order)
    maximum = design.new_zeros(())
    while support := tuple(islice(remaining, 64)):
        index = torch.tensor(support, device=design.device)
        restricted = gram[index[:, :, None], index[:, None, :]]
        eigenvalues = torch.linalg.eigvalsh(restricted)
        maximum = maximum.maximum((eigenvalues - 1).abs().amax())
    return maximum


def sparse_recovery_bound(tail, sparsity, noise, c0, c1):
    if sparsity < 1:
        raise ValueError("The recovery estimate requires positive sparsity.")
    return c0 * tail / math.sqrt(sparsity) + c1 * noise


def sparse_sample_rate(sparsity, dictionary):
    if min(sparsity, dictionary) < 1:
        raise ValueError("Use positive sparsity and dictionary size.")
    return sparsity * math.log(dictionary) ** 3


def coefficient_fidelity_bound(design, difference):
    return torch.linalg.vector_norm(design, dim=-1).amax() * torch.linalg.vector_norm(difference)


def sobol_delta_bound(coefficient_norm, error, variance):
    if not variance > 0:
        raise ValueError("The limit expression requires a positive reference variance.")
    return (2 * coefficient_norm * error + error**2) / variance


def sobol_indices(coefficients, multi_index):
    if multi_index.ndim != 2 or coefficients.shape[-1] != multi_index.shape[0]:
        raise ValueError("Supply one coefficient per polynomial term.")
    active = multi_index > 0
    additive = (active.sum(dim=-1) == 1)[:, None] & active
    squared = coefficients.square()
    variance = (squared * active.any(dim=-1)).sum(dim=-1)
    normalizer = torch.where(variance > 0, variance, 1).unsqueeze(-1)
    first = squared @ additive.to(squared) / normalizer
    total = squared @ active.to(squared) / normalizer
    return first, total, variance, torch.where(variance > 0, 1 - first.sum(dim=-1), 0)


def mean_action_sobol(coefficients, multi_index):
    if coefficients.ndim != 2 or not len(coefficients):
        raise ValueError("Provide one coefficient row per non-reference action.")
    first, total, _, _ = sobol_indices(coefficients, multi_index)
    return first.mean(dim=0), total.mean(dim=0)


def coefficient_bootstrap(design, observed, active, multi_index, *, repeats=200, level=0.95, generator=None):
    """Resample members with the active design fixed, then refit OLS."""
    if not 0 < level < 1 or repeats < 1 or not active:
        raise ValueError("Provide an active basis and valid bootstrap settings.")
    pick = torch.randint(len(design), (repeats, len(design)), device=design.device, generator=generator)
    fitted = (torch.linalg.pinv(design[:, active][pick]) @ observed[pick, None]).squeeze(-1)
    first, total, _, _ = sobol_indices(fitted, multi_index[list(active)])
    probs = first.new_tensor([(1-level)/2, (1+level)/2])
    return first.quantile(probs, dim=0), total.quantile(probs, dim=0)


def total_variation(policy, other):
    return (policy - other).abs().sum(dim=-1) / 2


def decision_fragility(policy):
    return total_variation(policy, policy.mean(dim=0)).mean(dim=0)


def decision_value_variation(policy, reward):
    center = policy.mean(dim=0)
    observed = (policy_values(policy, reward) - policy_values(center, reward)).abs().mean(dim=0)
    return observed, 2 * reward.abs().amax(dim=-1) * decision_fragility(policy)


def policy_values(policy, gold_reward):
    return (policy * gold_reward).sum(dim=-1)


def policy_value_curve(values, design, coefficients, indices, ordering):
    """Residual held-out value variance after resolving each cumulative mode set."""
    variance = values.var(correction=0)
    if not variance > 0:
        raise ValueError("Residual variance needs nonconstant held-out values.")
    resolved = torch.zeros(indices.shape[1], dtype=torch.bool, device=indices.device)
    series = []
    for mode in (None, *ordering):
        if mode is not None:
            resolved[mode] = True
        supported = ((indices == 0) | resolved).all(dim=-1)
        conditional = design[:, supported] @ coefficients[supported]
        series.append((values - conditional).var(correction=0) / variance)
    return torch.stack(series)


def training_noise_fraction(seed_policy, ensemble_policy, *, ilr=False):
    """Ratio of covariance traces; ILR variance equals centered-log-ratio trace."""
    def coordinates(value):
        if not ilr:
            return value
        if not (value > 0).all():
            raise ValueError("Log-ratio coordinates require positive action probabilities.")
        logarithm = value.log()
        return logarithm - logarithm.mean(dim=-1, keepdim=True)

    control = coordinates(seed_policy).var(dim=0, correction=0).sum(dim=-1)
    total = coordinates(ensemble_policy).var(dim=0, correction=0).sum(dim=-1)
    return control / total


def distance_correlation(x, y):
    if x.shape[0] != y.shape[0] or x.shape[0] < 2:
        raise ValueError("Supply paired samples for distance correlation.")

    def centered(value):
        u = value.reshape(len(value), -1)
        distance = torch.cdist(u, u)
        return distance - distance.mean(0) - distance.mean(1, keepdim=True) + distance.mean()

    a, b = centered(x), centered(y)
    norm = (a.square().mean() * b.square().mean()).sqrt()
    return ((a * b).mean().clamp_min(0) / norm).sqrt() if norm > 0 else norm


def shapley_effects(coalition_variance, dimensions):
    """Average normalized marginal variance reductions over all coalition orders."""
    features = frozenset(range(dimensions))
    total = coalition_variance(features)
    if not total > 0 or dimensions < 1:
        raise ValueError("Shapley effects require a positive explained variance.")
    cache = {features: total}

    def variance(terms):
        if terms not in cache:
            cache[terms] = coalition_variance(terms)
        return cache[terms]

    output = []
    for mode in range(dimensions):
        other = sorted(features - {mode})
        effect = 0
        for count in range(dimensions):
            weight = 1 / (dimensions * math.comb(dimensions - 1, count))
            for subset in combinations(other, count):
                group = frozenset(subset)
                effect = effect + weight * (variance(group | {mode}) - variance(group))
        output.append(torch.as_tensor(effect / total))
    return torch.stack(output)


def linear_gaussian_shapley(covariance, linear):
    cross = covariance @ linear

    def variance(subset):
        if not subset:
            return cross.new_zeros(())
        ids = torch.tensor(sorted(subset), device=linear.device, dtype=torch.long)
        selected = cross[ids]
        return selected @ torch.linalg.solve(covariance[ids[:, None], ids], selected)

    return shapley_effects(variance, len(linear))


def gaussian_calibration(truth, predicted, scale, *, level=0.95):
    if not 0 < level < 1 or not (scale > 0).all():
        raise ValueError("Use positive residual scales and a central confidence level in (0,1).")
    z = (truth - predicted) / scale
    pit = torch.special.ndtr(z)
    density = (-z.square() / 2).exp() / math.sqrt(2 * math.pi)
    crps = scale * (z * (2 * pit - 1) + 2 * density - 1 / math.sqrt(math.pi))
    cutoff = torch.special.ndtri(z.new_tensor((1 + level) / 2))
    return pit, crps, (z.abs() <= cutoff).to(z).mean(dim=0), 2 * cutoff * scale


def held_out_error(truth, predicted):
    """Relative MSE normalized by total test variance, and worst coordinate MSE."""
    if truth.ndim not in (1, 2) or not truth.numel() or truth.shape != predicted.shape:
        raise ValueError("Provide aligned held-out samples and predictions.")
    mse = (truth - predicted).square().mean(dim=0)
    variance = truth.var(dim=0, correction=0).sum()
    return mse.sum() / variance, mse.max()


def kolmogorov_smirnov(first, second=None):
    """Two-sided KS distance between empirical laws, or against Uniform(0, 1) for PIT values."""
    if first.ndim != 1 or not first.numel() or not first.isfinite().all() or not first.is_floating_point():
        raise ValueError("Provide a nonempty finite vector of observations.")
    first = first.sort().values
    if second is None:
        if not ((first >= 0) & (first <= 1)).all():
            raise ValueError("Uniform-reference PIT values must be in [0, 1].")
        n = len(first)
        rank = torch.arange(1, n + 1, dtype=first.dtype, device=first.device)
        return torch.maximum(rank / n - first, first - (rank - 1) / n).max()
    if second.ndim != 1 or not second.numel() or not second.isfinite().all():
        raise ValueError("The second empirical law needs finite observations.")
    second = second.to(first).sort().values
    points = torch.cat((first, second))
    cdf_first = torch.searchsorted(first, points, right=True).to(first) / len(first)
    cdf_second = torch.searchsorted(second, points, right=True).to(first) / len(second)
    return (cdf_first - cdf_second).abs().max()


def mahalanobis_squared(residual, covariance):
    solved = torch.linalg.solve(covariance, residual.unsqueeze(-1)).squeeze(-1)
    return (residual * solved).sum(dim=-1)


def standard_pca(samples, dimensions):
    if samples.ndim != 2 or len(samples) < 2 or not 0 < dimensions <= min(samples.shape):
        raise ValueError("Provide at least two ensemble members and a valid latent dimension.")
    center = samples.mean(dim=0)
    _, s, vh = torch.linalg.svd(samples - center, full_matrices=False)
    loadings = vh[:dimensions]
    scale = s[:dimensions] / math.sqrt(len(samples))
    if not (scale > 0).all():
        raise ValueError("All retained PCA coordinates need positive variance.")
    return center, loadings, scale, s[:dimensions].square() / s.square().sum()


def karhunen_loeve(mean, covariance, standardized_scores):
    values, basis = torch.linalg.eigh(covariance)
    steps = standardized_scores.shape[-1]
    if not 0 < steps <= len(values):
        raise ValueError("Supply a valid number of standardized Gaussian scores.")
    root = values.flip(0)[:steps].clamp_min(0).sqrt()
    return mean + (standardized_scores * root) @ basis.flip(-1)[:, :steps].T


def matern_five_halves(left, right, length_scale, *, variance=1.0):
    if not (length_scale > 0 and variance >= 0):
        raise ValueError("Use a positive length scale and nonnegative marginal variance.")
    r = math.sqrt(5) * torch.cdist(left, right) / length_scale
    return variance * (1 + r + r.square() / 3) * (-r).exp()


def wiener_approximation(time, duration, coordinates):
    j = torch.arange(coordinates.shape[-1], dtype=time.dtype, device=time.device) + 0.5
    phase = j * math.pi
    basis = math.sqrt(2 / duration) * (time[..., None] * phase / duration).sin()
    return (coordinates * duration / phase) @ basis.T


def linear_gaussian_network(parent_weights, noise):
    """Evaluate the acyclic linear model in a supplied topological ordering."""
    if parent_weights.ndim != 2 or parent_weights.shape != (noise.shape[-1],)*2 or parent_weights.triu().any():
        raise ValueError("Use a strictly lower triangular parent matrix.")
    return torch.linalg.solve_triangular(torch.eye(len(parent_weights), device=noise.device, dtype=noise.dtype)
                                         - parent_weights, noise.unsqueeze(-1), upper=False).squeeze(-1)


def soft_thompson(scores, temperature):
    if temperature <= 0:
        raise ValueError("Use a positive selection temperature.")
    return (scores / temperature).softmax(dim=-1)


def contention_policy(posterior_mean, draw, temperature, *, count=15):
    """Soft Thompson policy restricted to the highest posterior-mean actions."""
    if (posterior_mean.ndim != 1 or draw.shape[-1:] != posterior_mean.shape
            or not isinstance(count, int) or count < 1 or not posterior_mean.numel()):
        raise ValueError("Provide aligned action means and draws and a positive candidate count.")
    selected = posterior_mean.argsort(descending=True, stable=True)[:count]
    policy = soft_thompson(draw[..., selected], temperature)
    return torch.zeros_like(draw).index_copy(-1, selected, policy)


def contestedness(values, *, tolerance=0.1):
    if not values.ndim or not values.shape[-1] or not 0 <= tolerance <= 1:
        raise ValueError("Provide candidate values and a fractional tolerance in [0, 1].")
    best = values.amax(dim=-1, keepdim=True)
    return (values >= best - tolerance * best.abs()).sum(dim=-1)


def preference_loss(chosen_reward, rejected_reward):
    return F.softplus(rejected_reward - chosen_reward)


def reward_gap(proxy, gold):
    return proxy - gold
