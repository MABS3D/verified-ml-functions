"""Recovery-aware weights and reference kernels for the native merging formulas."""

import torch


def _divide(numerator, denominator, fallback=0.0):
    """Use the declared zero-denominator convention without evaluating a zero division."""
    valid = denominator != 0
    safe = torch.where(valid, denominator, 1)
    return torch.where(valid, numerator / safe, fallback)


def _weighted_sum(weights, values):
    weights = torch.as_tensor(weights, dtype=values.dtype, device=values.device)
    if weights.shape != values.shape[:1]:
        raise ValueError("Provide one weight per task.")
    return torch.tensordot(weights, values, dims=1)


def recovery_score(expert, reference):
    """Equation (1) and the continuous VLM score in Appendix E."""
    if expert.shape != reference.shape or expert.ndim == 0 or expert.shape[-1] == 0:
        raise ValueError("Provide equally shaped paired observations with a nonempty sample axis.")
    if expert.dtype == reference.dtype == torch.bool:
        gain = (expert & ~reference).sum(-1)
    else:
        gain = (expert - reference).clamp_min(0).sum(-1)
    return gain.clamp_min(1) / expert.shape[-1]


def recovery_weights(scores, gamma):
    if scores.ndim != 1 or not scores.numel() or (scores <= 0).any() or gamma < 0:
        raise ValueError("Provide positive scores for a nonempty task set and gamma >= 0.")
    return torch.softmax(gamma * scores.log(), dim=0) * scores.numel()


def aggregate(base, processed, weights, scale=1.0):
    return base + scale * _weighted_sum(weights, processed)


def fisher_merge(experts, fisher, weights, *, epsilon=1e-8, normalize=False):
    """Appendix (A2)–(A3). Normalize before applying the recovery weights."""
    if experts.ndim < 2 or fisher.shape != experts.shape or epsilon <= 0:
        raise ValueError("Fisher diagonals must match the stacked experts and epsilon must be positive.")
    tasks = experts.shape[0]
    h = (fisher + epsilon) / tasks
    if normalize:
        norm = torch.linalg.vector_norm(fisher.flatten(1), dim=-1)
        inverse = (norm + epsilon).reciprocal()
        a = inverse / inverse.sum()
        h = h * a.reshape((tasks,) + (1,) * (experts.ndim - 1))
    return _divide(_weighted_sum(weights, h * experts), _weighted_sum(weights, h))


def ties_merge(retained, weights, *, mean=False):
    """Appendix (A4)–(A5) for native trimmed and sign-consistent entries."""
    total = _weighted_sum(weights, retained)
    if not mean:
        return total
    mass = _weighted_sum(weights, (retained != 0).to(retained))
    return _divide(total, mass)


def _polar(matrix):
    left, _, right = torch.linalg.svd(matrix, full_matrices=False)
    return left @ right


def _spectral_inputs(vectors):
    if vectors.ndim != 3 or not all(vectors.shape):
        raise ValueError("Provide nonempty T x output x input matrix blocks.")
    if vectors.dtype in (torch.float16, torch.bfloat16):
        return vectors.float()
    return vectors


def tsv_merge(vectors, weights):
    """Appendix (A6)–(A7). Pad the retained factors before native polar transforms."""
    vectors = _spectral_inputs(vectors)
    tasks, m, n = vectors.shape
    rank = min(m, n)
    per_task = rank // tasks
    if not per_task:
        return vectors.new_zeros((m, n))
    u, s, h = torch.linalg.svd(vectors, full_matrices=False)
    retained = tasks * per_task
    u_cat = u[:, :, :per_task].permute(1, 0, 2).reshape(m, retained)
    h_cat = h[:, :per_task].reshape(retained, n)
    left = _polar(torch.nn.functional.pad(u_cat, (0, rank - retained)))[:, :retained]
    right = _polar(torch.nn.functional.pad(h_cat, (0, 0, 0, rank - retained)))[:retained]
    q = torch.as_tensor(weights, device=vectors.device, dtype=vectors.dtype)
    if q.shape != (tasks,):
        raise ValueError("Provide one weight per task.")
    return (left * (q[:, None] * s[:, :per_task]).flatten()) @ right


def iso_cts_merge(vectors, weights, rho):
    """Appendix (A8)–(A12). Keep the common component once."""
    vectors = _spectral_inputs(vectors)
    tasks, m, n = vectors.shape
    rank = min(m, n)
    if not 0 <= rho <= 1:
        raise ValueError("The common-space fraction must be in [0, 1].")
    d = round((rank - int(rank * rho)) / tasks)
    c = rank - tasks * d
    if c < 0:
        raise ValueError("The reported rounding rule gives a negative common rank for these dimensions.")
    common_u, common_s, common_h = torch.linalg.svd(vectors.sum(0), full_matrices=False)
    common_u, common_s, common_h = common_u[:, :c], common_s[:c], common_h[:c]
    residual = vectors - common_u @ (common_u.mT @ vectors)
    u, s, h = torch.linalg.svd(residual, full_matrices=False)
    left = _polar(torch.cat((u[:, :, :d].permute(1, 0, 2).reshape(m, tasks * d), common_u), 1))
    right = _polar(torch.cat((h[:, :d].reshape(tasks * d, n), common_h), 0))
    average = (s[:, :d].sum() + common_s.sum()) / rank
    q = torch.as_tensor(weights, dtype=vectors.dtype, device=vectors.device)
    if q.shape != (tasks,):
        raise ValueError("Provide one weight per task.")
    scales = torch.cat((q.repeat_interleave(d), q.new_ones(c)))
    return (left * (average * scales)) @ right


def gram(inputs):
    return inputs.mT @ inputs


def regmean_gram(inputs, shrinkage):
    averaged = gram(inputs) / inputs.shape[-2]
    diagonal = averaged.diagonal(dim1=-2, dim2=-1).diag_embed()
    return shrinkage * averaged + (1 - shrinkage) * diagonal


def df_stat(vectors, floor=1e-12):
    energy = vectors.square().sum(dim=(-2, -1), keepdim=True)
    return gram(vectors) / energy.clamp_min(floor)


def da_stat(inputs):
    values = gram(inputs)
    trace = values.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
    return _divide(values, trace)


def fit_error(update, target, statistics):
    difference = update - target
    return ((difference @ statistics) * difference).sum(dim=(-2, -1))


def quadratic_objective(update, targets, statistics, weights, anchor, ridge):
    return _weighted_sum(weights, fit_error(update, targets, statistics)) + ridge * (
        update - anchor
    ).square().sum()


def normal_system(targets, statistics, weights, anchor, ridge):
    system = _weighted_sum(weights, statistics)
    system = system + ridge * torch.eye(system.shape[-1], dtype=system.dtype, device=system.device)
    rhs = _weighted_sum(weights, targets @ statistics) + ridge * anchor
    return system, rhs


def right_solve(system, rhs, *, pseudoinverse=False):
    if pseudoinverse:
        return rhs @ torch.linalg.pinv(system)
    return torch.linalg.solve(system.mT, rhs.mT).mT


def reconstruct(targets, statistics, weights, anchor, ridge, *, pseudoinverse=False):
    system, rhs = normal_system(targets, statistics, weights, anchor, ridge)
    return right_solve(system, rhs, pseudoinverse=pseudoinverse)


def lot_norm_solution(features, scales, weights, fallback=0.0):
    g = features.square().sum(dim=-2)
    return _divide(_weighted_sum(weights, g * scales), _weighted_sum(weights, g), fallback)


def wudi_error(update, targets):
    return _divide(
        ((update - targets) @ targets.mT).square().sum(dim=(-2, -1)),
        targets.square().sum(dim=(-2, -1)),
    )


def ace_system(vectors, weights, epsilon, gate):
    """Appendix (A16). Return the corrected system and the optional spectral direction."""
    centered = vectors - vectors.mean(dim=-2, keepdim=True)
    g = gram(centered)
    scale = g.diagonal(dim1=-2, dim2=-1).sum(-1) + 1e-12 if gate else g.new_ones(g.shape[0])
    s = g / scale[:, None, None]
    identity = torch.eye(g.shape[-1], device=g.device, dtype=g.dtype)
    h = s + (epsilon / scale)[:, None, None] * identity
    h_total = _weighted_sum(weights, h)
    q = torch.as_tensor(weights, dtype=g.dtype, device=g.device)
    correction = _weighted_sum(q, s).mean(dim=0)
    if gate:
        energy = vectors.square().sum(dim=(-2, -1)).mean()
        correction = _divide(correction, energy)
    rhs = _weighted_sum(q, centered @ h)
    direction = _weighted_sum(q, vectors @ (s - _divide(h_total, q.sum()))) if gate else None
    return h_total + correction, rhs, direction


def ace_reconstruct(vectors, weights, epsilon, gate, rank):
    system, rhs, direction = ace_system(vectors, weights, epsilon, gate)
    try:
        core = right_solve(system, rhs)
    except torch.linalg.LinAlgError:
        core = right_solve(system, rhs, pseudoinverse=True)
    if direction is None or rank == 0:
        return core
    if not 0 < rank <= min(core.shape):
        raise ValueError("The correction rank must fit the solved matrix.")
    u, singular, h = torch.linalg.svd(core + direction, full_matrices=False)
    return core + singular[:rank].mean() * (u[:, :rank] @ h[:rank])


def mean_and_tail20(expert, measured):
    if expert.shape != measured.shape or expert.ndim != 1 or not expert.numel():
        raise ValueError("Provide paired task accuracies for a nonempty task set.")
    retention = _divide(measured, expert)
    k = expert.numel() // 5
    tail = retention.sort().values[:k].mean() if k else measured.new_zeros(())
    return measured.mean(), tail


def paired_bootstrap_gain(expert, native, weighted, indices):
    """Use the same indices for the three systems and recompute each tail."""
    if not (len(expert) == len(native) == len(weighted) == len(indices)):
        raise ValueError("Provide observations and resampling indices for the same tasks.")
    def resample(system):
        return torch.stack([x[ix].mean() for x, ix in zip(system, indices, strict=True)])
    q = resample(expert)
    before = mean_and_tail20(q, resample(native))
    after = mean_and_tail20(q, resample(weighted))
    return tuple(100 * (y - x) for x, y in zip(before, after, strict=True))
