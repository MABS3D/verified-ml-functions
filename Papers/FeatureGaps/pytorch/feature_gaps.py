"""Contrastive PCA, token feature readouts and the contextual-QA gap."""

import torch
from torch.nn import functional as F

from Papers.ScalingPastMemorization.pytorch.scaling import auroc
from Papers.Shared.pytorch.uncertainty import cross_entropy, entropy, kl


def uncertainty_split(truth, actual, *, reverse=False):
    p, q = (actual, truth) if reverse else (truth, actual)
    return cross_entropy(p, q), entropy(p), kl(p, q)


def steering_risk(truth, steered_logits):
    return kl(truth, steered_logits.softmax(dim=-1)).mean()


def log_partition_derivative(logits, direction):
    if logits.shape != direction.shape or not logits.ndim or not logits.shape[-1]:
        raise ValueError("Provide a derivative direction for each nonempty set of logits.")
    return (logits.softmax(dim=-1) * direction).sum(dim=-1)


def projection_gap(head, target_hidden, actual_hidden):
    target, actual = F.linear(target_hidden, head), F.linear(actual_hidden, head)
    divergence = F.kl_div(actual.log_softmax(-1), target.log_softmax(-1), log_target=True,
                          reduction="none").sum(dim=-1)
    bound = 2 * torch.linalg.matrix_norm(head, ord=2) * torch.linalg.vector_norm(target_hidden - actual_hidden, dim=-1)
    return divergence, bound


def contrastive_directions(direct, reference, *, centered=True):
    """Top singular direction per feature and layer, with deterministic orientation."""
    if direct.shape != reference.shape or direct.ndim < 2 or min(direct.shape[-2:]) < 2:
        raise ValueError("Provide matching contrastive banks with a sample and hidden axis.")
    rows = direct - reference
    work = rows - rows.mean(dim=-2, keepdim=True) if centered else rows
    _, s, vh = torch.linalg.svd(work, full_matrices=False)
    if (s[..., 0] == 0).any():
        raise ValueError("The contrastive observations must identify a nonzero direction.")
    vector = vh[..., 0, :]
    pivot = vector.gather(-1, vector.abs().argmax(dim=-1, keepdim=True))
    alignment = (rows.mean(dim=-2) * vector).sum(dim=-1, keepdim=True)
    return vector * torch.where(alignment != 0, alignment.sign(), pivot.sign())


def token_coefficients(hidden, direction, mask=None):
    projected = (hidden * direction.unsqueeze(-2)).sum(dim=-1)
    if not projected.shape[-1]:
        raise ValueError("Provide at least one generation token.")
    if mask is None:
        return projected.mean(dim=-1)
    if mask.shape != projected.shape or mask.dtype != torch.bool or not mask.any(dim=-1).all():
        raise ValueError("Provide one aligned mask with at least one selected token per example.")
    return projected.masked_fill(~mask, 0).sum(dim=-1) / mask.sum(dim=-1)


def feature_gap(direction, alpha, beta):
    if alpha.shape != beta.shape or direction.shape[-2] != alpha.shape[-1]:
        raise ValueError("Provide one alpha and beta coefficient per feature direction.")
    return torch.matmul((beta - alpha).unsqueeze(-2), direction).squeeze(-2)


def layered_representation(directions, coefficients):
    """Reconstruct the last hidden state by the paper's sum over layers and directions."""
    if directions.ndim != 3 or coefficients.ndim < 2 or directions.shape[:2] != coefficients.shape[-2:]:
        raise ValueError("Supply [layer, feature, hidden] directions and matching coefficient axes.")
    return torch.einsum("...lf,lfd->...d", coefficients, directions)


def gap_norms(direction, alpha, beta, selected):
    """Evaluate the full norm, the restricted norm and the absolute difference."""
    if selected.dtype != torch.bool or selected.shape != direction.shape[-2:-1]:
        raise ValueError("Provide one Boolean selection flag per feature.")
    full = torch.linalg.vector_norm(feature_gap(direction, alpha, beta), dim=-1)
    partial = torch.linalg.vector_norm(feature_gap(direction[..., selected, :], alpha[..., selected],
                                                   beta[..., selected]), dim=-1)
    return full, partial, (full - partial).abs()


def pair_ranking_objective(uncertainty, correct):
    """The joint strict-order probability in §2.3 under two independent draws."""
    if (uncertainty.ndim != 1 or not uncertainty.numel() or uncertainty.shape != correct.shape
            or correct.dtype != torch.bool or not uncertainty.isfinite().all()):
        raise ValueError("Provide one finite uncertainty and Boolean correctness label per item.")
    available = uncertainty[correct].sort().values
    failures = uncertainty[~correct].contiguous()
    return torch.searchsorted(available, failures).sum().to(torch.float64) / (len(uncertainty)**2)


def uncertainty_auroc(uncertainty, correct):
    """AUROC conditional on a correct/incorrect pair, with half credit at ties."""
    if uncertainty.ndim != 1 or uncertainty.shape != correct.shape or correct.dtype != torch.bool:
        raise ValueError("Supply aligned uncertainties and correctness labels.")
    return auroc(uncertainty[~correct], uncertainty[correct])


def ensemble_logit(alpha, weights):
    return (alpha * (weights - 1)).sum(dim=-1)


def weight_loss(alpha, weights, correct):
    """Binary cross entropy of the scalar ensemble of feature-gap coefficients."""
    return F.binary_cross_entropy_with_logits(ensemble_logit(alpha, weights), correct.to(alpha))


def rejection_ratio(score, correctness):
    """Accuracy gain relative to random and oracle rejection, averaging tied scores."""
    if score.ndim != 1 or score.shape != correctness.shape or not score.numel() or not score.isfinite().all():
        raise ValueError("Provide finite paired per-generation observations.")
    quality = correctness.to(score)
    total = score.numel()
    scores, order = score.sort(descending=True)
    _, group, count = scores.unique_consecutive(return_inverse=True, return_counts=True)
    means = quality.new_zeros(count.numel()).scatter_add_(0, group, quality[order]) / count
    k = torch.arange(1, total + 1, device=score.device)
    actual = (means[group].cumsum(0) / k).mean()
    oracle = (quality.sort(descending=True).values.cumsum(0) / k).mean()
    random = quality.mean()
    if oracle == random:
        raise ValueError("PRR requires an informative oracle ordering.")
    return (actual - random) / (oracle - random)


def select_feature_layers(coefficients, correctness):
    """Select the layer with the highest PRR on labelled calibration examples."""
    if coefficients.ndim != 3 or coefficients.shape[-1] != correctness.numel():
        raise ValueError("Supply feature by layer by example coefficients.")
    table = torch.stack([torch.stack([rejection_ratio(layer, correctness) for layer in feature])
                         for feature in coefficients])
    return table.argmax(dim=-1), table
