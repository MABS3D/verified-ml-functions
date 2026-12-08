"""Random-subnetwork Fisher–Laplace scores for fixed-noise diffusion trajectories."""

import math
import torch


def diffusion_schedule(beta, *, convention="algorithm"):
    """Return α, cumulative α, a, b and reverse noise variance for the selected convention."""
    if beta.ndim != 1 or not beta.numel() or not ((beta > 0) & (beta < 1)).all():
        raise ValueError("Provide a nonempty vector of diffusion beta values in (0,1).")
    alpha = 1 - beta
    cumulative = alpha.cumprod(dim=0)
    previous = torch.cat((beta.new_ones(1), cumulative[:-1]))
    if convention == "algorithm":
        a = alpha.rsqrt()
        b = a * beta / (1 - cumulative).sqrt()
    elif convention == "appendix":
        a = (1 - beta / (1 - cumulative).sqrt()) / alpha.sqrt()
        b = (beta / alpha).sqrt()
    else:
        raise ValueError("Select the algorithm or appendix parameterization.")
    noise = (1 - previous) / (1 - cumulative) * beta
    return alpha, cumulative, a, b, noise


def forward_step(state, noise, alpha):
    alpha = torch.as_tensor(alpha, dtype=state.dtype, device=state.device)
    return alpha.sqrt() * state + (1 - alpha).sqrt() * noise


def section_one_noise_variance(beta, previous_alpha, cumulative):
    """Literal stochastic variance as printed in §1.1."""
    return beta * (1 - previous_alpha) / (1 - cumulative)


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


def _whitened_jacobian(fisher, queries, regularization):
    if (fisher.ndim != 2 or fisher.shape[0] != fisher.shape[1] or queries.shape[-1] != fisher.shape[-1]
            or not math.isfinite(regularization) or regularization <= 0):
        raise ValueError("Provide matching Fisher precision, query Jacobians and positive damping.")
    identity = torch.eye(fisher.shape[0], dtype=fisher.dtype, device=fisher.device)
    factor = torch.linalg.cholesky(fisher + regularization * identity)
    return torch.linalg.solve_triangular(factor, queries.mT, upper=False)


def ridge_solve_covariance(fisher, queries, regularization):
    approximate = _whitened_jacobian(fisher, queries, regularization)
    return approximate.mT @ approximate


def fisher_trace_scores(fisher, queries, regularization, *, a=None, b=None):
    traces = _whitened_jacobian(fisher, queries, regularization).square().sum(dim=(-2, -1))
    if a is None and b is None:
        return traces
    if a is None or b is None or a.ndim != 1 or a.shape != b.shape or traces.shape != a.shape or not len(a):
        raise ValueError("Provide a trace and two coefficients per diffusion step.")
    earlier = torch.cat((a.new_ones(1), a.cumprod(0)[:-1]))
    return ((earlier * b).square() * traces).sum()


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


def flare_sample_and_score(denoise, parameters, calibration, calibration_times, terminal, beta, regularization,
                           *, count, generator=None):
    """Execute the deterministic reference trajectory and randomized trace from Algorithm 1."""
    _, _, a, b, _ = diffusion_schedule(beta)
    states = fixed_noise_trajectory(lambda x, t: denoise(parameters, x, t), terminal,
                                    terminal.new_zeros((len(beta), *terminal.shape)), a, b)
    score, indices = flare_score(denoise, parameters, calibration, calibration_times, states[1:], a, b,
                                 regularization, count=count, generator=generator)
    return states[0], score, indices


def fisher_vector_product(denoise, parameters, calibration, times, direction, *, damping=0.0):
    """Apply the GGN as a mean of VJP(JVP(v)), without constructing the Jacobian."""
    if len(calibration) != len(times) or not len(calibration) or direction.shape != parameters.shape:
        raise ValueError("Provide calibration pairs and one parameter-direction vector.")
    product = torch.zeros_like(direction)
    for state, time in zip(calibration, times):
        def at_state(value):
            return denoise(value, state, time)

        _, tangent = torch.func.jvp(at_state, (parameters,), (direction,))
        _, transpose = torch.func.vjp(at_state, parameters)
        product = product + transpose(tangent)[0]
    return product / len(calibration) + damping * direction


def conjugate_gradient(apply_precision, rhs, *, tolerance=1e-8, max_iterations=None):
    """Solve a positive-definite precision system; convergence is checked by residual norm."""
    if rhs.ndim != 1 or not rhs.numel() or not 0 < tolerance < 1:
        raise ValueError("Provide a nonempty right-hand side and a relative tolerance in (0,1).")
    iterations = 2 * rhs.numel() if max_iterations is None else max_iterations
    if iterations < 1:
        raise ValueError("The solve requires at least one iteration.")
    state = torch.zeros_like(rhs)
    residual = direction = rhs
    squared = residual @ residual
    threshold = tolerance**2 * squared
    if squared == 0:
        return state
    for _ in range(iterations):
        image = apply_precision(direction)
        curvature = direction @ image
        if not (curvature.isfinite() and curvature > 0):
            raise torch.linalg.LinAlgError("The precision operator must be positive definite.")
        step = squared / curvature
        state = state + step * direction
        residual = residual - step * image
        current = residual @ residual
        if current <= threshold:
            return state
        direction = residual + (current / squared) * direction
        squared = current
    raise torch.linalg.LinAlgError("The precision solve did not reach the requested tolerance.")


def trace_with_precision_operator(query, operator, *, tolerance=1e-8, max_iterations=None):
    if query.ndim != 2 or not query.numel():
        raise ValueError("Provide output-by-parameter Jacobian rows.")
    return torch.stack([row @ conjugate_gradient(operator, row, tolerance=tolerance, max_iterations=max_iterations)
                        for row in query]).sum()


def spectral_jvp_innovation(denoise, parameters, state, time, eigenvalues, eigenvectors, coefficient=1.0):
    """Low-rank covariance projection using only JVPs, with eigenvectors in columns."""
    if eigenvalues.ndim != 1 or not eigenvalues.numel() or eigenvectors.shape != (parameters.numel(), len(eigenvalues)):
        raise ValueError("Supply the eigenvalues and parameter-space eigenvectors.")
    tangent = torch.stack([torch.func.jvp(lambda p: denoise(p, state, time).flatten(),
                                          (parameters,), (vector,))[1]
                           for vector in eigenvectors.unbind(-1)], dim=-1)
    return coefficient**2 * (tangent * eigenvalues) @ tangent.mT


def subspace_diagnostics(design, query):
    """Appendix B condition number, leverage coherence and alignment energies."""
    if design.ndim != 2 or query.ndim != 2 or design.shape[0] != query.shape[0] or not design.numel():
        raise ValueError("Match the row spaces of the regression design and target.")
    left, singular, _ = torch.linalg.svd(design, full_matrices=False)
    rank = int(torch.linalg.matrix_rank(design))
    if not rank:
        raise ValueError("The design must have positive rank.")
    basis = left[:, :rank]
    projected = basis.mT @ query
    residual = query - basis @ projected
    return (singular[0] / singular[rank - 1], basis.square().sum(-1).amax(),
            projected.square().sum(), residual.square().sum())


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


def monte_carlo_cross_term(denoise, center, terminal, noise, a, b, precision, standard_draws):
    """Appendix G covariance diagonals using the same fixed noise on all posterior paths."""
    if (center.ndim != 1 or standard_draws.ndim != 2 or standard_draws.shape[1:] != center.shape
            or len(standard_draws) < 2 or precision.shape != (center.numel(),) * 2):
        raise ValueError("Provide a parameter center, its positive-definite precision, and at least two draws.")
    factor = torch.linalg.cholesky(precision)
    offsets = torch.linalg.solve_triangular(factor.mT, standard_draws.mT, upper=True).mT

    def trajectory(parameters):
        return fixed_noise_trajectory(lambda x, t: denoise(parameters, x, t), terminal, noise, a, b)[1:]

    shared = trajectory(center)
    jacobians = torch.stack([denoiser_jacobian(denoise, center, x, t) for t, x in enumerate(shared)])
    whitened = torch.linalg.solve_triangular(factor, jacobians.mT, upper=False)
    marginal = whitened.square().sum(dim=-2)
    sample_states = torch.stack([trajectory(center + offset).reshape(len(a), -1) for offset in offsets])
    linearized = torch.einsum("tdp,sp->std", jacobians, offsets)
    sample_states = sample_states - sample_states.mean(dim=0)
    linearized = linearized - linearized.mean(dim=0)
    cross = (sample_states * linearized).sum(dim=0) / (len(offsets) - 1)
    return marginal, cross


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


def noninferiority_statistic(relative, threshold):
    if relative.ndim != 1 or relative.numel() < 2:
        raise ValueError("At least two independent relative effects are required.")
    standard_error = relative.std(correction=1) / math.sqrt(len(relative))
    if standard_error == 0:
        raise ValueError("The t statistic needs nonzero variance.")
    return (relative.mean() - threshold) / standard_error, len(relative) - 1


def discriminator_accuracy(prediction, labels):
    if prediction.shape != labels.shape or not prediction.numel():
        raise ValueError("Supply aligned discriminator predictions and labels.")
    return (prediction == labels).to(torch.float64).mean()


def strict_ranking_auc(positive, negative):
    if positive.ndim != 1 or negative.ndim != 1 or not positive.numel() or not negative.numel():
        raise ValueError("Supply a nonempty score vector for each class.")
    ordered = negative.sort().values.contiguous()
    return torch.searchsorted(ordered, positive.contiguous()).to(torch.float64).mean() / len(negative)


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
