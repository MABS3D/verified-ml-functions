"""Task-vector parameterizations, orthogonal diagnostics and S-RandOpt."""

import torch


def task_wise(base, task_vectors, coefficients):
    coefficients = torch.as_tensor(coefficients, dtype=base.dtype, device=base.device)
    if task_vectors.shape[1:] != base.shape or coefficients.shape != task_vectors.shape[:1]:
        raise ValueError("Provide one coefficient per task vector with the base shape.")
    return base + torch.tensordot(coefficients, task_vectors, dims=1)


def layer_wise(base, task_vectors, coefficients):
    return {
        name: task_wise(weight, task_vectors[name], coefficients[name])
        for name, weight in base.items()
    }


def coefficient_gradient(vectors, weight_gradient):
    return vectors.reshape(vectors.shape[0], weight_gradient.numel()) @ weight_gradient.flatten()


def project_update(vectors: torch.Tensor, update: torch.Tensor, *, tol=None):
    """Return parallel and perpendicular parts using the row span, including rank deficiency."""
    if vectors.shape[1:] != update.shape:
        raise ValueError("Every task vector must match the update shape.")
    matrix = vectors.reshape(vectors.shape[0], update.numel())
    if not matrix.numel():
        return torch.zeros_like(update), update.clone()
    if matrix.dtype in (torch.bfloat16, torch.float16):
        matrix = matrix.float()
    _, singular, right = torch.linalg.svd(matrix, full_matrices=False)
    if tol is None:
        tol = max(matrix.shape) * torch.finfo(matrix.dtype).eps * singular.max()
    basis = right[singular > tol]
    parallel = (basis.mT @ (basis @ update.flatten().to(basis))).reshape_as(update).to(update)
    return parallel, update - parallel


def sample_candidates(initial, vectors, downhill, *, alpha, beta, count, generator=None):
    """Appendix C.5 with independent uniform draws on the stated intervals."""
    if alpha < 0 or beta < 0 or count < 0 or downhill.shape != initial.shape:
        raise ValueError("Intervals and sample count must be valid and downhill must match initial.")
    if vectors.shape[1:] != initial.shape:
        raise ValueError("All task vectors must match the initialization shape.")
    kw = dict(device=initial.device, dtype=initial.dtype, generator=generator)
    a = (2 * torch.rand((count, vectors.shape[0]), **kw) - 1) * alpha
    b = torch.rand(count, **kw) * beta
    task_step = torch.tensordot(a, vectors, dims=1)
    return initial + task_step + b.reshape((count,) + (1,) * initial.ndim) * downhill


def l2_sp(weight, initial, alpha=3.0):
    return alpha * (weight - initial).square().sum() / 2


def lora_delta(b, a, alpha=32.0):
    return (alpha / a.shape[0]) * (b @ a)


def pseudo_label_loss(merged_logits, expert_logits, *, hard=False):
    log_probabilities = merged_logits.log_softmax(dim=-1)
    if hard:
        winner = expert_logits.argmax(dim=-1, keepdim=True)
        return -log_probabilities.gather(-1, winner).mean()
    return -(expert_logits.softmax(dim=-1) * log_probabilities).sum(-1).mean()


def prediction_entropy(logits):
    return -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1)


def jensen_shannon(p, q):
    middle = (p + q) / 2
    def entropy(weights):
        return -torch.special.xlogy(weights, weights).sum(-1)
    return entropy(middle) - (entropy(p) + entropy(q)) / 2
