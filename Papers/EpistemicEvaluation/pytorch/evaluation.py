"""Realized risk, regret, selective frontiers and active acquisition objectives."""

import math
import torch

from Papers.ScalingPastMemorization.pytorch.scaling import auroc
from Papers.Shared.pytorch.uncertainty import cross_entropy, entropy, kl, member_mean, mutual_information, weighted_mixture


def classification_components(truth, predicted, *, loss="log"):
    """Return total loss, Bayes risk and regret against the full label law."""
    if truth.shape != predicted.shape or truth.ndim < 1 or not truth.shape[-1]:
        raise ValueError("Provide aligned categorical predictive distributions.")
    if loss == "log":
        return cross_entropy(truth, predicted), entropy(truth), kl(truth, predicted)
    if loss == "brier":
        aleatoric = 1 - truth.square().sum(-1)
        regret = (truth - predicted).square().sum(-1)
    elif loss == "zero-one":
        bayes = truth.amax(dim=-1)
        actual = truth.gather(-1, predicted.argmax(dim=-1, keepdim=True)).squeeze(-1)
        aleatoric, regret = 1 - bayes, bayes - actual
    else:
        raise ValueError("Classification loss must be log, brier or zero-one.")
    return aleatoric + regret, aleatoric, regret


def posterior_components(member_laws, *, loss="log"):
    model = member_laws.mean(dim=0)
    parts = classification_components(member_laws, model.expand_as(member_laws), loss=loss)
    return tuple(part.mean(dim=0) for part in parts)


def regression_components(values, truth, prediction, *, loss="squared"):
    """Compute realized risk against a finite measure of annotator responses."""
    if values.ndim != 1 or truth.shape != prediction.shape or truth.shape[-1] != len(values):
        raise ValueError("Provide a common value support and two aligned laws.")
    if loss == "squared":
        oracle = (truth * values).sum(-1)
        model = (prediction * values).sum(-1)
        aleatoric = (truth * (values - oracle[..., None]).square()).sum(-1)
        regret = (model - oracle).square()
        return aleatoric + regret, aleatoric, regret
    if loss != "absolute":
        raise ValueError("Regression loss must be squared or absolute.")
    ordered, index = values.sort()
    truth, prediction = truth[..., index], prediction[..., index]
    oracle = ordered[(truth.cumsum(dim=-1) >= 0.5).long().argmax(dim=-1)]
    model = ordered[(prediction.cumsum(dim=-1) >= 0.5).long().argmax(dim=-1)]
    actual = (truth * (ordered - model[..., None]).abs()).sum(dim=-1)
    aleatoric = (truth * (ordered - oracle[..., None]).abs()).sum(dim=-1)
    return actual, aleatoric, actual - aleatoric


def posterior_regression_components(values, member_laws, weights=None, *, loss="squared"):
    """Average loss against per-member label laws for the posterior-predictive Bayes act."""
    law = weighted_mixture(member_laws, weights)
    parts = regression_components(values, member_laws, law.expand_as(member_laws), loss=loss)
    return tuple(member_mean(part, weights) for part in parts)


def conditional_risks(mass, acceptance, total, regret):
    weight = mass * acceptance
    coverage = weight.sum(dim=-1)
    if not (coverage > 0).all():
        raise ValueError("Selective risk requires positive coverage.")
    generalized = torch.stack(((weight * total).sum(-1), (weight * regret).sum(-1)), dim=-1)
    return coverage, generalized / coverage.unsqueeze(-1), generalized


def _tie_means(score, observations):
    ordered, indices = score.sort(stable=True)
    _, tie, count = ordered.unique_consecutive(return_inverse=True, return_counts=True)
    totals = observations.new_zeros((len(count), observations.shape[-1]))
    totals.index_add_(0, tie, observations[indices])
    return (totals / count[:, None])[tie]


def _low_score_cut(score, mass, coverage):
    support = mass > 0
    order = score[support].argsort()
    ordered, weight = score[support][order], mass[support][order]
    target = coverage * weight.sum()
    position = torch.searchsorted(weight.cumsum(0), target).clamp_max(len(ordered) - 1)
    boundary = ordered[position]
    below = weight[ordered < boundary].sum()
    tied = weight[ordered == boundary].sum()
    return boundary, ((target - below) / tied).clamp(0, 1)


def acceptance_at_coverage(score, mass, coverage):
    """Accept low scores with a common fractional probability at the boundary."""
    if (score.ndim != 1 or score.shape != mass.shape or score.isnan().any()
            or not mass.isfinite().all() or not (mass >= 0).all() or not (mass.sum() > 0)
            or not 0 <= coverage <= 1):
        raise ValueError("Provide nonnegative input masses, valid scores and coverage in [0, 1].")
    if coverage in (0, 1):
        return torch.full_like(mass, coverage)
    boundary, fraction = _low_score_cut(score, mass, coverage)
    return (score < boundary).to(mass) + (score == boundary).to(mass) * fraction


def risk_regret_curve(score, total, regret, *, generalized=False):
    """Return the expected prefix curve under a uniform order within tied scores."""
    if score.ndim != 1 or score.shape != total.shape or score.shape != regret.shape or not score.numel():
        raise ValueError("Provide one score, risk and regret value per item.")
    if score.isnan().any() or not (total.isfinite() & regret.isfinite()).all():
        raise ValueError("A curve requires valid scores and finite measurements.")
    count = torch.arange(1, len(score) + 1, dtype=total.dtype, device=score.device)
    averages = _tie_means(score, torch.stack((total, regret), dim=-1)).cumsum(0)
    values = averages / (len(score) if generalized else count[:, None])
    return torch.cat(((count / len(score))[:, None], values), dim=-1)


def normalized_areas(score, total, regret, *, generalized=False):
    actual = risk_regret_curve(score, total, regret, generalized=generalized)[:, 1:].mean(0)
    oracle = torch.stack([risk_regret_curve(loss, loss, loss, generalized=generalized)[:, 1].mean()
                          for loss in (total, regret)])
    random = risk_regret_curve(torch.zeros_like(score), total, regret, generalized=generalized)[:, 1:].mean(0)
    denominator = random - oracle
    return actual, torch.where(denominator > 0, (actual - oracle) / denominator, torch.nan)


def weighted_oracle_score(aleatoric, regret, ratio):
    return (1 - ratio) * aleatoric + ratio * regret


def lagrangian_threshold(risk_weight, regret_weight, coverage_weight):
    if min(risk_weight, regret_weight) < 0:
        raise ValueError("Risk and regret multipliers must be nonnegative.")
    normalizer = 2 * risk_weight + regret_weight
    if normalizer <= 0:
        raise ValueError("A nondegenerate score needs a positive combined multiplier.")
    return (risk_weight + regret_weight) / normalizer, coverage_weight / normalizer


def selective_coverage_multiplier(optimal, minimum_coverage_multiplier, budget_multiplier, budget):
    return optimal + minimum_coverage_multiplier + budget_multiplier * budget


def feasible_frontier(points, *, risk_limit=math.inf, regret_limit=math.inf, min_coverage=0):
    """Evaluate the three constrained objectives on a supplied surface."""
    coverage, risk, regret = points.unbind(-1)
    valid_risk, valid_regret, valid_cov = risk <= risk_limit, regret <= regret_limit, coverage >= min_coverage
    choices = (coverage[valid_risk & valid_regret], risk[valid_cov & valid_regret], regret[valid_cov & valid_risk])
    extrema = (torch.max, torch.min, torch.min)
    return tuple(reduce(values) if values.numel() else None for reduce, values in zip(extrema, choices))


def _surface(weights, a, e, total, regret):
    return torch.cat([risk_regret_curve(w[0] * a + w[1] * e, total, regret) for w in weights], dim=0)


def oracle_surface(total, aleatoric, regret, *, count=51):
    if count < 2:
        raise ValueError("Include both endpoints of the oracle direction range.")
    ratio = torch.linspace(0.5, 1, count, dtype=total.dtype, device=total.device)
    return _surface(torch.stack((1 - ratio, ratio), dim=-1), aleatoric, regret, total, regret)


def achievable_surface(total, regret, estimated_a, estimated_e, *, count=361):
    if count < 2:
        raise ValueError("Provide at least two directions.")
    angle = torch.arange(count, device=total.device, dtype=total.dtype) * (2 * math.pi / count)
    scale = torch.stack((estimated_a.std(correction=0), estimated_e.std(correction=0)))
    scale = torch.where(scale > 0, scale, 1)
    weights = torch.stack((angle.cos(), angle.sin()), -1) / scale
    weights = torch.cat((weights, total.new_tensor([[1, 0], [0, 1], [1, 1]])))
    return _surface(weights, estimated_a, estimated_e, total, regret)


def igd_plus(reference, estimated, *, block=1024):
    """Exact directional distance on finite surfaces, streamed over both axes."""
    if (reference.ndim != 2 or not reference.numel() or estimated.shape[1:] != reference.shape[1:]
            or not estimated.numel() or block < 1):
        raise ValueError("Supply two nonempty aligned point clouds.")
    total = reference.new_zeros(())
    for ideal in reference.split(block):
        minimum = ideal.new_full((len(ideal),), torch.inf)
        for proposed in estimated.split(block):
            distances = (proposed[None] - ideal[:, None]).clamp_min(0).square().sum(-1)
            minimum = minimum.minimum(distances.amin(dim=-1))
        total = total + minimum.sqrt().sum()
    return total / len(reference)


def normalized_pareto_gap(reference, estimated, mean_risk, mean_regret, *, block=1024):
    if min(mean_risk, mean_regret) <= 0:
        raise ValueError("Both full-coverage risks must be positive for the normalized surface.")

    def normalize(surface):
        coverage, risk, regret = surface.unbind(dim=-1)
        return torch.stack((1 - coverage, risk / mean_risk, regret / mean_regret), dim=-1)

    oracle = normalize(reference)
    random = igd_plus(oracle, oracle.new_tensor([[0., 1., 1.]]), block=block)
    if random == 0:
        raise ValueError("The random reference gap is zero.")
    return igd_plus(oracle, normalize(estimated), block=block) / random


def likelihood_ratio(in_distribution, out_distribution):
    if in_distribution.shape != out_distribution.shape or not ((in_distribution >= 0) & (out_distribution >= 0)).all():
        raise ValueError("Supply aligned nonnegative densities.")
    return torch.where(out_distribution > 0, out_distribution / in_distribution, 0)


def detector_cost_threshold(false_positive_cost, false_negative_cost):
    if not (false_positive_cost >= 0 and false_negative_cost > 0):
        raise ValueError("The ratio requires a positive cost for false negatives.")
    return false_positive_cost / false_negative_cost


def ood_detection_metrics(id_score, ood_score, threshold, *, false_positive_cost=1, false_negative_cost=1):
    fpr = (id_score > threshold).to(id_score).mean()
    tpr = (ood_score > threshold).to(ood_score).mean()
    cost = false_positive_cost * fpr + false_negative_cost * (1 - tpr)
    return auroc(ood_score, id_score), fpr, tpr, cost


def false_positive_at_tpr(id_score, ood_score, *, target=0.95):
    """FPR of a higher-is-OOD score at the specified TPR, randomizing the boundary ties."""
    if (id_score.ndim != 1 or ood_score.ndim != 1 or not id_score.numel() or not ood_score.numel()
            or id_score.isnan().any() or ood_score.isnan().any() or not 0 < target < 1):
        raise ValueError("Provide valid nonempty score vectors and target TPR in (0, 1).")
    id_score, ood_score = id_score.to(torch.float64), ood_score.to(torch.float64)
    boundary, fraction = _low_score_cut(-ood_score, torch.ones_like(ood_score), target)
    return ((id_score > -boundary).to(id_score) + (id_score == -boundary).to(id_score) * fraction).mean()


def bald(probabilities):
    return mutual_information(probabilities)


def batch_learning_objective(point_label_law, post_acquisition_risk):
    """Expected retrained risk over the product of the selected points' label laws."""
    if (point_label_law.ndim != 2 or not point_label_law.shape[1]
            or not (point_label_law >= 0).all()
            or not torch.allclose(point_label_law.sum(dim=-1), torch.ones_like(point_label_law[:, 0]))):
        raise ValueError("Provide a normalized categorical law for each selected point.")
    batch_size, classes = point_label_law.shape
    if post_acquisition_risk.shape != (classes,) * batch_size:
        raise ValueError("Provide the retrained risk for every joint label outcome.")
    mass = point_label_law.new_ones(())
    for law in point_label_law:
        mass = mass.unsqueeze(-1) * law
    return (mass * post_acquisition_risk).sum()


def error_reduction(point_label_law, deployment_mass, current_regret, prospective_regret):
    """Evaluate each candidate's expected reduction across the deployment and label laws."""
    shape = (*point_label_law.shape, deployment_mass.numel())
    if prospective_regret.shape != shape or current_regret.shape != deployment_mass.shape:
        raise ValueError("Prospective regret must have candidate, new label, and deployment axes.")
    improvement = (current_regret - prospective_regret) @ deployment_mass
    return (point_label_law * improvement).sum(dim=-1)


def learning_curve_mean(per_round):
    if not per_round.ndim or not per_round.shape[-1]:
        raise ValueError("Provide at least one evaluated retraining round.")
    return per_round.mean(dim=-1)


def radial_features(x, centers, widths):
    widths = torch.as_tensor(widths, dtype=x.dtype, device=x.device).flatten()
    if not (widths > 0).all():
        raise ValueError("Gaussian widths must be positive.")
    radius = (x[..., None, None] - centers) / widths[:, None]
    return (-radius.square()).exp().flatten(start_dim=-2)


def rossellini(x):
    return (1 - 0.8 * (-((x - 0.3) / 0.08).square()).exp()) * (0.2 / (x + 0.16).pow(3)).sin()


def original_rossellini(x, noise):
    return (0.2 / (x + 0.16).pow(3)).sin() + noise


def rossellini_densities(x, well, *, domain=(0.01, 1.0), attenuation=0.02):
    """Appendix B.3 training and deployment densities on the chosen well and domain."""
    low, high = domain
    start, stop = well
    if not (0 <= low <= start <= stop <= high <= 1 and low < high and 0 < attenuation <= 1):
        raise ValueError("Use a nonempty subdomain of [0, 1] containing the well.")
    normalization = high**2 - low**2 - (1 - attenuation) * (stop**2 - start**2)
    in_domain = (x >= low) & (x <= high)
    in_well = (x >= start) & (x <= stop)
    weight = torch.where(in_well, x.new_tensor(attenuation), x.new_tensor(1.0))
    return torch.where(in_domain, 2 * x * weight / normalization, 0), in_domain.to(x) / (high - low)


def ridge_target_weights(features, target, *, penalty=0.001):
    if features.ndim != 2 or not features.numel() or target.shape != features.shape[:1] or not penalty > 0:
        raise ValueError("Provide a nonempty design, aligned targets, and a positive ridge penalty.")
    identity = torch.eye(features.shape[1], dtype=features.dtype, device=features.device)
    return torch.linalg.solve(features.mT @ features + penalty * identity, features.mT @ target)


def jaccard(first, second):
    if first.shape != second.shape or first.dtype != torch.bool or second.dtype != torch.bool:
        raise ValueError("Provide aligned Boolean selection masks.")
    union = (first | second).sum()
    return (first & second).sum() / union if union else torch.ones((), device=first.device)


def observation_variance(x):
    return 4 * x.pow(4) + 0.001


def linear_posterior(features, target, noise, prior_precision=30.0):
    if features.ndim != 2 or target.shape != features.shape[:1] or noise.shape != target.shape:
        raise ValueError("Match each design row to a target and a noise variance.")
    if not (noise > 0).all() or prior_precision <= 0:
        raise ValueError("Positive noise and prior precision are required.")
    weighted = features / noise[:, None]
    identity = torch.eye(features.shape[-1], dtype=features.dtype, device=features.device)
    factor = torch.linalg.cholesky(features.T @ weighted + prior_precision * identity)
    mean = torch.cholesky_solve((weighted.T @ target)[:, None], factor).squeeze(-1)
    return mean, torch.cholesky_inverse(factor)


def gaussian_scores(features, mean, covariance, truth, noise, deployment_mass):
    """One-step expected error reduction, BALD and true squared-loss scores in B.3."""
    error = features @ mean - truth
    products = (features @ covariance) @ features.T
    variance = products.diagonal()
    gain = products / (noise + variance)[:, None]
    after = (error[None] - gain * error[:, None]).square() + gain.square() * noise[:, None]
    regret = error.square()
    return noise + regret, regret, 0.5 * (variance / noise).log1p(), (regret[None] - after) @ deployment_mass
