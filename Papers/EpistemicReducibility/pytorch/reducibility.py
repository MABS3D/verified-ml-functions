"""Finite acquisition experiments, information gain and screened Gaussian probes."""

import math
import torch

from Papers.Shared.pytorch.uncertainty import binary_law, entropy, mutual_information


def two_region_floor(epsilon):
    p = torch.as_tensor(epsilon, dtype=torch.float64)
    return math.log(2) - entropy(binary_law(p))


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
