"""Random-subnetwork Fisher–Laplace scores for fixed-noise diffusion trajectories."""

import math
import torch


def diffusion_schedule(beta):
    """Return alpha, cumulative alpha, and the coefficients printed in Appendix A."""
    if beta.ndim != 1 or not beta.numel() or not ((beta > 0) & (beta < 1)).all():
        raise ValueError("Provide a nonempty vector of diffusion beta values in (0,1).")
    alpha = 1 - beta
    cumulative = alpha.cumprod(dim=0)
    previous = torch.cat((beta.new_ones(1), cumulative[:-1]))
    a = (1 - beta / (1 - cumulative).sqrt()) / alpha.sqrt()
    b = (beta / alpha).sqrt()
    noise = (1 - previous) / (1 - cumulative) * beta
    return alpha, cumulative, a, b, noise


def forward_step(state, noise, alpha):
    alpha = torch.as_tensor(alpha, dtype=state.dtype, device=state.device)
    return alpha.sqrt() * state + (1 - alpha).sqrt() * noise


def reverse_step(state, epsilon, noise, a, b):
    return a * state - b * epsilon + noise


def fixed_noise_trajectory(denoise, terminal, noise, a, b):
    """Return states x_0 through x_T for explicit reverse noise and step coefficients."""
    if noise.shape != (len(a), *terminal.shape) or a.shape != b.shape or a.ndim != 1:
        raise ValueError("Supply one noise vector and two coefficients per step.")
    x = terminal
    states = [x]
    for t in range(len(a) - 1, -1, -1):
        x = reverse_step(x, denoise(x, t), noise[t], a[t], b[t])
        states.append(x)
    return torch.stack(list(reversed(states)))


def subnetwork_indices(parameters, count, *, generator=None):
    if parameters.ndim != 1 or not isinstance(count, int) or not 1 <= count <= len(parameters):
        raise ValueError("Provide a flat parameter vector and a valid subnetwork size.")
    return torch.randperm(len(parameters), device=parameters.device, generator=generator)[:count]


def denoiser_jacobian(denoise, parameters, state, time, *, indices=None):
    """Differentiate the denoiser with the state fixed, restricting differentiation to I."""
    if parameters.ndim != 1:
        raise ValueError("The denoiser must receive a one-dimensional parameter vector.")
    if indices is None:
        return torch.func.jacrev(lambda p: denoise(p, state, time).flatten())(parameters)
    if (indices.ndim != 1 or indices.dtype != torch.long or not indices.numel()
            or indices.unique().numel() != indices.numel() or ((indices < 0) | (indices >= parameters.numel())).any()):
        raise ValueError("Provide distinct valid parameter indices.")
    return torch.func.jacrev(
        lambda p: denoise(parameters.index_copy(0, indices, p), state, time).flatten()
    )(parameters[indices])


def fisher_gauss_newton(jacobians):
    if jacobians.ndim != 3 or not jacobians.numel():
        raise ValueError("Supply sample, output and parameter Jacobian axes.")
    return (jacobians.mT @ jacobians).mean(dim=0)


def ridge_solve_covariance(fisher, queries, regularization):
    if (fisher.ndim != 2 or fisher.shape[0] != fisher.shape[1] or queries.shape[-1] != fisher.shape[-1]
            or not math.isfinite(regularization) or regularization <= 0):
        raise ValueError("Provide matching Fisher precision, query Jacobians and positive damping.")
    identity = torch.eye(fisher.shape[0], dtype=fisher.dtype, device=fisher.device)
    factor = torch.linalg.cholesky(fisher + regularization * identity)
    approximate = torch.linalg.solve_triangular(factor, queries.mT, upper=False)
    return approximate.mT @ approximate


def fisher_trace_scores(fisher, queries, regularization, *, a=None, b=None):
    covariance = ridge_solve_covariance(fisher, queries, regularization)
    if a is None and b is None:
        return covariance.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    return propagated_covariance(covariance, a, b).diagonal().sum()


def flare_score(denoise, parameters, calibration, calibration_times, trajectory, a, b, regularization,
                *, count, generator=None):
    """Fit the selected Fisher block once and score reference states x_1 through x_T."""
    if len(calibration) != len(calibration_times) or not len(calibration) or len(trajectory) != len(a):
        raise ValueError("Provide aligned calibration states/times and one reference state per step.")
    indices = subnetwork_indices(parameters, count, generator=generator)
    train = torch.stack([denoiser_jacobian(denoise, parameters, x, t, indices=indices)
                         for x, t in zip(calibration, calibration_times)])
    query = torch.stack([denoiser_jacobian(denoise, parameters, x, t, indices=indices)
                         for t, x in enumerate(trajectory)])
    return fisher_trace_scores(fisher_gauss_newton(train), query, regularization, a=a, b=b), indices


def propagated_covariance(local, a, b):
    """Unroll independent innovations in chronological order t=1,...,T."""
    if a is None or b is None or a.ndim != 1 or a.shape != b.shape or not len(a) or local.shape[0] != len(a):
        raise ValueError("Provide one local covariance and two coefficients per diffusion step.")
    earlier = torch.cat((a.new_ones(1), a.cumprod(0)[:-1]))
    return torch.einsum("t,tij->ij", (earlier * b).square(), local)


def minimum_norm_covariance(population_jacobian, query):
    """The Moore–Penrose solution of J_pop^T X = J_t^T and its X^T X."""
    if population_jacobian.ndim != 2 or query.ndim != 2 or population_jacobian.shape[1] != query.shape[1]:
        raise ValueError("Provide aligned population and query Jacobian columns.")
    solution = torch.linalg.pinv(population_jacobian.T) @ query.T
    return solution.T @ solution, solution


def subspace_relative_rate(parameters, rank_factor, coherence, selected, failure, condition):
    return math.sqrt(parameters * rank_factor * coherence / (selected * failure)) * condition


def spectral_innovation(jacobian, eigenvalues, eigenvectors, coefficient=1.0):
    projected = jacobian @ eigenvectors
    return coefficient ** 2 * (projected * eigenvalues) @ projected.mT


def cross_covariance(states, innovation, *, correction=1):
    if states.ndim < 2 or innovation.ndim < 2 or states.shape[0] != innovation.shape[0] or len(states) <= correction:
        raise ValueError("Supply matching sample axes with more samples than the covariance correction.")
    x, y = states - states.mean(0), innovation - innovation.mean(0)
    return x.mT @ y / (len(x) - correction)


def total_covariance(conditional_covariance, conditional_means):
    return conditional_covariance.mean(dim=0) + cross_covariance(conditional_means, conditional_means, correction=0)


def exact_propagation(state_covariance, innovation_covariance, cross, a, b):
    return a**2 * state_covariance + b**2 * innovation_covariance - a*b * (cross + cross.mT)


def directional_bounds(state_variance, innovation_variance, a, b, delta):
    if delta <= 0:
        raise ValueError("Young's inequality requires a positive scale.")
    base = a ** 2 * state_variance + b ** 2 * innovation_variance
    margin = abs(a * b) * (delta * state_variance + innovation_variance / delta)
    return base - margin, base + margin


def lipschitz_cross_bound(lipschitz, jacobian, parameter_covariance):
    norm = torch.linalg.matrix_norm(jacobian, ord=2)
    trace = parameter_covariance.diagonal().sum()
    top = torch.linalg.eigvalsh(parameter_covariance)[-1]
    return lipschitz * norm * (trace * top).sqrt()


def compare_cross_term(a, b, marginal, estimated_cross):
    """Appendix G diagonal recurrences with and without a measured cross term."""
    if (marginal.ndim != 2 or marginal.shape != estimated_cross.shape or marginal.shape[0] != len(a)
            or a.shape != b.shape or a.ndim != 1 or not len(a)):
        raise ValueError("Provide one diagonal covariance and cross term per step.")
    without, with_cross = marginal.new_zeros(marginal.shape[-1]), marginal.new_zeros(marginal.shape[-1])
    for t in range(len(a) - 1, -1, -1):
        local = b[t].square() * marginal[t]
        without = a[t].square() * without + local
        with_cross = a[t].square() * with_cross + local - 2 * a[t] * b[t] * estimated_cross[t]
    u0, u1 = without.sum(), with_cross.sum()
    return u0, u1, (u1 - u0) / u0


def gap_closure(filtered, unfiltered):
    denominator = abs(0.5 - unfiltered)
    if denominator == 0:
        raise ValueError("Gap closure is undefined when unfiltered accuracy is one half.")
    return (abs(0.5 - filtered) - denominator) / denominator


def squared_norm_gap_bound(reference, relative_error):
    return (2 + relative_error) * relative_error * reference**2


def bimodal_signal(t, sign, noise=0):
    return sign * torch.sin(2 * math.pi * t) + noise


def chirp(t, amplitude, frequency, rate, noise=0):
    return amplitude * torch.sin(2 * math.pi * (frequency * t + rate * t.square() / 2)) + noise


def damped_sinusoid(t, amplitude, decay, frequency, phase, noise=0):
    return amplitude * torch.exp(-decay * t) * torch.sin(2 * math.pi * frequency * t + phase) + noise
