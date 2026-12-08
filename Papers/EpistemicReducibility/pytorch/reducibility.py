"""Finite acquisition experiments, information gain and screened Gaussian probes."""

import math
import torch

from Papers.Shared.pytorch.uncertainty import binary_law, entropy, mutual_information


def two_region_floor(epsilon):
    p = torch.as_tensor(epsilon, dtype=torch.float64)
    return math.log(2) - entropy(binary_law(p))


def two_region_posterior(epsilon, covariates, labels):
    """Likelihoods of an arbitrary realized context and its two-component posterior."""
    epsilon = torch.as_tensor(epsilon, dtype=torch.float64, device=covariates.device)
    if (epsilon.ndim or not 0 <= epsilon < 0.5 or covariates.shape != labels.shape
            or covariates.dtype != torch.bool or labels.dtype != torch.bool or covariates.ndim != 1):
        raise ValueError("Provide aligned binary context covariates and labels.")
    off_support = labels[covariates]
    probabilities = torch.stack((epsilon, 1 - epsilon))
    success = off_support.sum()
    likelihood = (torch.special.xlogy(success, probabilities)
                  + torch.special.xlogy(len(off_support) - success, 1 - probabilities))
    likelihood = likelihood - (~covariates).sum() * math.log(2)
    if not likelihood.isfinite().any():
        raise ValueError("The realized context has zero probability in both components.")
    return likelihood.exp(), likelihood.softmax(dim=0)


def _binomial_mass(n, p):
    count = torch.arange(n + 1, dtype=p.dtype, device=p.device)
    combinatorial = math.lgamma(n + 1) - (count + 1).lgamma() - (n - count + 1).lgamma()
    return (combinatorial + torch.special.xlogy(count, p) + torch.special.xlogy(n - count, 1 - p)).exp()


def epistemic_after_probes(epsilon, probes):
    """Exact binomial sufficient statistic for the noisy two-region model."""
    p = torch.as_tensor(epsilon, dtype=torch.float64)
    if p.ndim or not 0 <= p < 0.5 or not isinstance(probes, int) or probes < 0:
        raise ValueError("Use a scalar noise rate below one half and a nonnegative probe count.")
    mass0, mass1 = _binomial_mass(probes, p), _binomial_mass(probes, 1 - p)
    total = mass0 + mass1
    valid = total > 0
    posterior = mass1[valid] / total[valid]
    query = p + (1 - 2 * p) * posterior
    return (total[valid] * (entropy(binary_law(query)) - entropy(binary_law(p)))).sum() / 2


def epistemic_with_overlap(epsilon, overlap, draws):
    probability = torch.as_tensor(overlap, dtype=torch.float64)
    if probability.ndim or not 0 <= probability <= 1 or not isinstance(draws, int) or draws < 0:
        raise ValueError("Use an overlap probability and a nonnegative number of draws.")
    epsilon = torch.as_tensor(epsilon, device=probability.device, dtype=probability.dtype)
    mass = _binomial_mass(draws, probability)
    if overlap == 0:
        return two_region_floor(epsilon)
    if overlap == 1:
        return epistemic_after_probes(epsilon, draws)
    conditional = torch.stack([epistemic_after_probes(epsilon, k) for k in range(draws + 1)])
    return mass @ conditional


def probe_bounds(epsilon, k):
    rho = 2 * math.sqrt(epsilon * (1 - epsilon))
    return two_region_floor(epsilon) * rho ** (2 * k) / 2, rho ** k


def overlap_bounds(epsilon, eta, n):
    rho = 2 * math.sqrt(epsilon * (1 - epsilon))
    return two_region_floor(epsilon) * (1 - eta * (1 - 2 * epsilon) ** 2) ** n / 2, (1 - eta * (1 - rho)) ** n


def observation_value(joint):
    """The two exact decompositions of the value of Z, for a joint law J × Y × Z."""
    if joint.ndim != 3 or not joint.numel() or not (joint >= 0).all() or not torch.isclose(joint.sum(), joint.new_tensor(1)):
        raise ValueError("Provide a normalized nonnegative joint tensor.")
    summarize = lambda x: entropy(x.reshape(-1))
    h_j, h_y, h_z = (summarize(joint.sum(dim=axes)) for axes in ((1, 2), (0, 2), (0, 1)))
    h_jy, h_jz, h_yz = (summarize(joint.sum(dim=k)) for k in (2, 1, 0))
    h_joint = summarize(joint)
    before_y = h_j + h_y - h_jy
    after_y = h_jz + h_yz - h_z - h_joint
    before_z = h_j + h_z - h_jz
    after_z = h_jy + h_yz - h_y - h_joint
    return before_y - after_y, before_z - after_z


def gaussian_probe(context, probe_cross, query_cross, cross, probe_diagonal, query_diagonal, noise, amplitude):
    """Screen the probe and query by the in-support context, then condition on the query."""
    if context.ndim != 2 or context.shape[0] != context.shape[1] or probe_cross.shape != query_cross.shape:
        raise ValueError("Provide square context covariance and aligned cross-covariances.")
    if probe_cross.shape != (context.shape[0],):
        raise ValueError("Probe and query each need one covariance per context point.")
    solved = torch.linalg.solve(context, torch.stack((probe_cross, query_cross), dim=-1))
    inv_probe, inv_query = solved.unbind(dim=-1)
    gamma = query_diagonal - query_cross @ inv_query
    delta = cross - probe_cross @ inv_query
    residual = probe_diagonal + noise - probe_cross @ inv_probe
    schur = noise + amplitude ** 2 * gamma
    slope = amplitude * delta / schur
    variance = residual - slope * amplitude * delta
    beta = inv_probe - (slope * amplitude).unsqueeze(-1) * inv_query
    return slope, variance, beta


def explicit_block_inverse(context, query_cross, query_diagonal, noise, amplitude):
    identity = torch.eye(context.shape[0], device=context.device, dtype=context.dtype)
    a_inv = torch.linalg.solve(context, identity)
    b = a_inv @ query_cross
    s = noise + amplitude ** 2 * (query_diagonal - query_cross @ b)
    diagonal = a_inv + (amplitude ** 2 / s) * b.outer(b)
    off_diagonal = (-amplitude / s * b)[:, None]
    return torch.cat((torch.cat((diagonal, off_diagonal), dim=1),
                      torch.cat((off_diagonal.T, s.reciprocal().reshape(1, 1)), dim=1)), dim=0)


def squared_exponential(x, y, scale):
    return (-0.5 * ((x - y) / scale).square()).exp()


def amplitude_kernel(correlation, amplitudes):
    """Multiply a common correlation matrix by the component amplitudes at each input."""
    if correlation.ndim < 2 or correlation.shape[-2:] != (amplitudes.shape[-1],) * 2:
        raise ValueError("Supply compatible correlation and amplitude axes.")
    return amplitudes[..., :, None] * correlation * amplitudes[..., None, :]


def gp_mixture_posterior(covariance, labels, prior, noise, *, observed_queries=True):
    """Condition the component GPs and update their mixture probabilities by the evidence."""
    if (covariance.ndim != 3 or covariance.shape[1] != covariance.shape[2]
            or labels.ndim != 1 or len(labels) >= covariance.shape[1]
            or prior.shape != covariance.shape[:1] or not (prior >= 0).all()
            or not torch.isclose(prior.sum(), prior.new_tensor(1))
            or not math.isfinite(noise) or noise <= 0):
        raise ValueError("Provide component covariances, a normalized prior and positive noise.")
    n = len(labels)
    context = covariance[:, :n, :n]
    cross = covariance[:, :n, n:]
    identity = torch.eye(n, dtype=covariance.dtype, device=covariance.device)
    factor = torch.linalg.cholesky(context + noise * identity)
    response = labels.expand(covariance.shape[0], n).unsqueeze(-1)
    solved = torch.linalg.solve_triangular(factor, torch.cat((response, cross), dim=-1), upper=False)
    residual, projected = solved[:, :, :1], solved[:, :, 1:]
    quadratic = residual.square().sum(dim=(-1, -2))
    log_det = 2 * factor.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1)
    log_mass = prior.log() - (n * math.log(2 * math.pi) + log_det + quadratic) / 2
    means = (projected.mT @ residual).squeeze(-1)
    conditional = covariance[:, n:, n:] - projected.mT @ projected
    if observed_queries:
        conditional = conditional + noise * torch.eye(conditional.shape[-1], device=conditional.device,
                                                      dtype=conditional.dtype)
    return log_mass.softmax(dim=0), means, conditional


def gaussian_mixture_information(mass, mean, variance, *, order=64):
    """Approximate component/observation information by standard-normal quadrature."""
    if (mass.ndim != 1 or mean.shape != mass.shape or variance.shape != mass.shape
            or not (mass >= 0).all() or not torch.isclose(mass.sum(), mass.new_tensor(1))
            or not (variance > 0).all() or not isinstance(order, int) or order < 2):
        raise ValueError("Provide normalized Gaussian components with positive variance and quadrature order ≥ 2.")
    active = mass > 0
    mass, mean, variance = mass[active], mean[active], variance[active]
    off_diagonal = torch.arange(1, order, device=mean.device, dtype=mean.dtype).sqrt()
    nodes, vectors = torch.linalg.eigh(off_diagonal.diag(1) + off_diagonal.diag(-1))
    samples = mean[:, None] + variance.sqrt()[:, None] * nodes
    log_density = -((samples[..., None] - mean).square() / variance + (2 * math.pi * variance).log()) / 2
    log_mixture = (log_density + mass.log()).logsumexp(dim=-1)
    displacement = log_density.diagonal(dim1=0, dim2=2).mT - log_mixture
    return mass @ (displacement @ vectors[0].square())


def interpolation_limit(design, labels, initial, query, initialization_scale, prior_scale):
    """The least-squares limit and two distinct query variances in Theorem 6."""
    if design.ndim != 2 or labels.shape != design.shape[:1] or query.shape[-1] != design.shape[1]:
        raise ValueError("Supply the design, aligned targets and the tested query coordinates.")
    pseudoinverse = torch.linalg.pinv(design)
    project = torch.eye(design.shape[1], dtype=design.dtype, device=design.device) - pseudoinverse @ design
    weight = initial @ project.T + pseudoinverse @ labels
    norm_squared = (query @ project).square().sum(dim=-1)
    return weight, initialization_scale ** 2 * norm_squared, prior_scale ** 2 * norm_squared


def ensemble_disagreement(member_laws):
    return mutual_information(member_laws)


def hoeffding_falsification(first, second, components, level=0.05):
    if components < 2 or not (0 < level < 1) or not first.numel() or not second.numel():
        raise ValueError("Provide at least two components, two samples and a significance level in (0,1).")
    radii = [math.log(components) * math.sqrt(math.log(2 / level) / (2 * x.numel())) for x in (first, second)]
    difference = second.mean() - first.mean()
    return difference, sum(radii), bool(difference < -sum(radii))
