"""Deep-ensemble, resampling, Laplace and influence-function EU estimates."""

import torch
from torch.nn import functional as F

from Papers.HRMerge.pytorch.diagnostics import spearman
from Papers.Shared.pytorch.uncertainty import entropy, mutual_information, weighted_mixture


def bootstrap_weights(size, members, *, scheme="dirichlet", dtype=torch.float64, device=None, generator=None):
    """Return size-scaled weights, with each bootstrap member having mean weight one."""
    if not isinstance(size, int) or not isinstance(members, int) or min(size, members) < 1:
        raise ValueError("Both dataset size and the bootstrap count must be positive integers.")
    if scheme == "dirichlet":
        values = torch.empty((members, size), dtype=dtype, device=device).exponential_(generator=generator)
        return size * values / values.sum(dim=-1, keepdim=True)
    if scheme == "multinomial":
        samples = torch.randint(size, (members, size), device=device, generator=generator)
        return torch.zeros_like(samples, dtype=dtype).scatter_add_(-1, samples, torch.ones_like(samples, dtype=dtype))
    raise ValueError("Select Dirichlet or multinomial bootstrap weights.")


def weighted_training_loss(logits, targets, weights):
    if logits.ndim != 2 or targets.shape != logits.shape[:-1] or weights.shape != targets.shape:
        raise ValueError("Each training row needs one target and one weight.")
    mass = weights.sum()
    if not ((weights >= 0).all() and mass > 0):
        raise ValueError("The training weights must be nonnegative with positive total.")
    return (weights * F.cross_entropy(logits, targets, reduction="none")).sum() / mass


def deep_ensemble(probabilities):
    return mutual_information(probabilities)


def nested_bootstrap(probabilities):
    """Separate the seed and resampling terms for bootstrap by seed law banks."""
    if probabilities.ndim < 3 or not probabilities.shape[0] or not probabilities.shape[1]:
        raise ValueError("Provide nonempty bootstrap, seed and class axes.")
    per_bootstrap = probabilities.mean(dim=1)
    resampling = mutual_information(per_bootstrap)
    seed = (entropy(per_bootstrap) - entropy(probabilities).mean(dim=1)).mean(dim=0)
    total = entropy(per_bootstrap.mean(dim=0)) - entropy(probabilities).mean(dim=(0, 1))
    return resampling, seed, total


def bootstrap_predictions(train_and_predict, weights, seeds):
    """Run the caller's estimator for each deterministic bootstrap-weight/seed pair."""
    seeds = tuple(seeds)
    if weights.ndim != 2 or not weights.shape[0] or not seeds:
        raise ValueError("Supply both bootstrap and seed replicates.")
    return torch.stack([torch.stack([train_and_predict(row, seed) for seed in seeds]) for row in weights])


def asymptotic_information(probability, jacobian, parameter_covariance):
    """Leading mutual-information term using the already-scaled parameter covariance."""
    if (jacobian.shape[:-1] != probability.shape or parameter_covariance.shape[-2:] != (jacobian.shape[-1],)*2
            or not (probability > 0).all()):
        raise ValueError("Match positive class probabilities, their gradients and parameter covariance.")
    variance = ((jacobian @ parameter_covariance) * jacobian).sum(dim=-1)
    return (variance / probability).sum(dim=-1) / 2


def laplace_information(probability, jacobian, objective_precision, prior_precision):
    matrix = objective_precision + prior_precision
    solved = torch.linalg.solve(matrix, jacobian.mT).mT
    if not (probability > 0).all() or probability.shape != jacobian.shape[:-1]:
        raise ValueError("The probability support must match the positive Fisher weights.")
    return ((jacobian * solved).sum(dim=-1) / probability).sum(dim=-1) / 2


def entropy_derivatives(probability):
    if not (probability > 0).all():
        raise ValueError("Entropy derivatives require positive probabilities.")
    return -1 - probability.log(), -probability.reciprocal(), probability.reciprocal().square()


def entropy_taylor(center, probabilities, *, intermediate=None):
    """Return the constant, linear, quadratic, and optional coordinate remainder terms."""
    gradient, hessian, _ = entropy_derivatives(center)
    movement = probabilities - center
    linear = (gradient * movement).sum(dim=-1)
    quadratic = (hessian * movement.square()).sum(dim=-1) / 2
    if intermediate is None:
        return entropy(center), linear, quadratic
    _, _, third = entropy_derivatives(intermediate)
    return entropy(center), linear, quadratic, (movement.pow(3) * third).sum(dim=-1) / 6


def empirical_second_order(probabilities):
    center = weighted_mixture(probabilities)
    if not (center > 0).all():
        raise ValueError("The Taylor approximation requires a positive predictive mean.")
    return (probabilities.var(dim=0, correction=0) / center).sum(dim=-1) / 2


def through_origin(x, y):
    if x.shape != y.shape or not x.numel() or x.square().sum() == 0:
        raise ValueError("Match predictor and outcome with a nonzero predictor.")
    return (x * y).sum() / x.square().sum()


def compare_estimators(resampling, seed, ensemble):
    return through_origin(seed, resampling), through_origin(seed, ensemble), spearman(ensemble, seed)


def influence_parameters(base, weights, influence):
    if influence.ndim != 2 or weights.shape[-1] != influence.shape[0] or base.shape != influence.shape[1:]:
        raise ValueError("Provide one parameter influence vector per training example.")
    return base + (weights - 1) @ influence
