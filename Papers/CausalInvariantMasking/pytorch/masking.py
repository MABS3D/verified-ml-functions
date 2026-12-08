"""Causal-invariant view selection, semantic KL and expected embedding drift."""

import math
import torch
from torch.nn import functional as F

from Papers.Shared.pytorch.uncertainty import entropy, kl


def sequence_statistics(probability, token_ids, valid=None):
    """Autoregressive log probability and perplexity for observed tokens."""
    if probability.ndim < 2 or not probability.shape[-1] or token_ids.shape != probability.shape[:-1]:
        raise ValueError("Provide prefix laws and their observed token IDs.")
    if token_ids.dtype != torch.long:
        raise ValueError("Token IDs must be long integers.")
    if valid is None:
        valid = torch.ones_like(token_ids, dtype=torch.bool)
    if valid.shape != token_ids.shape or valid.dtype != torch.bool or not valid.any(dim=-1).all():
        raise ValueError("Provide at least one valid token per sequence.")
    observed = token_ids[valid]
    if ((observed < 0) | (observed >= probability.shape[-1])).any():
        raise ValueError("Each valid token must belong to the vocabulary.")
    selected = probability.gather(-1, token_ids.masked_fill(~valid, 0).unsqueeze(-1)).squeeze(-1)
    selected = selected.masked_fill(~valid, 1)
    log_probability = selected.log().sum(dim=-1)
    return log_probability, (-log_probability / valid.sum(dim=-1)).exp()


def union_roi(image, boxes, *, largest_fraction=0.8, fallback_fraction=0.5):
    """Crop the union of valid xyxy pixel boxes, using a centered fallback."""
    if image.ndim < 2 or boxes.ndim != 2 or boxes.shape[1] != 4 or not boxes.isfinite().all():
        raise ValueError("Provide an image and finite xyxy boxes.")
    height, width = image.shape[-2:]
    if not height or not width or not 0 < largest_fraction <= 1 or not 0 < fallback_fraction <= 1:
        raise ValueError("Image dimensions and area fractions must be positive.")
    bounds = boxes.new_tensor([width, height, width, height])
    boxes = boxes.clamp_min(0).minimum(bounds)
    size = boxes[:, 2:] - boxes[:, :2]
    valid = (size > 0).all(dim=-1) & (size.prod(dim=-1) <= height * width * largest_fraction)
    if not valid.any():
        crop_height, crop_width = max(1, round(height * fallback_fraction)), max(1, round(width * fallback_fraction))
        y, x = (height - crop_height) // 2, (width - crop_width) // 2
        return image[..., y:y + crop_height, x:x + crop_width]
    boxes = boxes[valid]
    x, y = boxes[:, :2].amin(dim=0).floor().long().tolist()
    right, bottom = boxes[:, 2:].amax(dim=0).ceil().long().tolist()
    return image[..., y:bottom, x:right]


def semantic_law(sequence_probability, labels, classes):
    """Aggregate sequence mass by an entailment cluster shared by both views."""
    if labels.shape != sequence_probability.shape or labels.dtype != torch.long or not labels.numel():
        raise ValueError("Provide one cluster per sequence probability.")
    if not ((labels >= 0) & (labels < classes)).all() or not (sequence_probability >= 0).all():
        raise ValueError("Cluster indices and probability masses are out of range.")
    mass = sequence_probability.new_zeros((*labels.shape[:-1], classes))
    mass.scatter_add_(-1, labels, sequence_probability)
    total = mass.sum(dim=-1, keepdim=True)
    if not (total > 0).all():
        raise ValueError("Each observation requires positive sequence mass.")
    return mass / total


def semantic_divergence(original, masked):
    return kl(masked, original)


def semantic_entropy(sequence_probability, labels, classes):
    return entropy(semantic_law(sequence_probability, labels, classes))


def cumulant_statistics(masked_log_law, shift, time=0.0):
    """Log moment and its first three derivatives for the bounded energy shift."""
    if masked_log_law.shape != shift.shape or not masked_log_law.shape[-1]:
        raise ValueError("Align the masked semantic law and energy shift.")
    shifted = masked_log_law - time * shift
    weights = shifted.softmax(-1)
    average = (weights * shift).sum(-1)
    centered = average.unsqueeze(-1) - shift
    return shifted.logsumexp(-1), -average, (weights * centered.square()).sum(-1), (weights * centered.pow(3)).sum(-1)

def energy_diagnostics(causal, original, masked):
    """Evaluate the likelihood ratio, exact Jensen gap and second-order term."""
    p = -(causal + original)
    q = -(causal + masked)
    shift = original - masked
    log_q = q.log_softmax(dim=-1)
    ratio = shift + (p.logsumexp(dim=-1) - q.logsumexp(dim=-1)).unsqueeze(-1)
    average = (log_q.exp() * shift).sum(dim=-1)
    jensen = (log_q - shift).logsumexp(dim=-1) + average
    approximation = (log_q.exp() * (shift - average.unsqueeze(-1)).square()).sum(dim=-1) / 2
    return ratio, jensen, approximation


def expected_embedding(probability, embedding):
    if embedding.ndim != 2 or embedding.shape[0] != probability.shape[-1]:
        raise ValueError("Provide one embedding per vocabulary item.")
    if (torch.linalg.vector_norm(embedding, dim=-1) == 0).any():
        raise ValueError("Each token embedding must have a direction.")
    return probability @ F.normalize(embedding, dim=-1)


def embedding_drift(original_probability, embedding, masked_ids, valid=None):
    """Sum drift across tokens, then average the sequence totals."""
    if masked_ids.ndim < 2 or masked_ids.shape != original_probability.shape[:-1]:
        raise ValueError("Provide masked token IDs for each original prefix law.")
    if valid is None:
        valid = torch.ones_like(masked_ids, dtype=torch.bool)
    if valid.shape != masked_ids.shape or valid.dtype != torch.bool or not valid.any(dim=-1).all():
        raise ValueError("Supply a Boolean mask with at least one valid token per sample.")
    center = expected_embedding(original_probability, embedding)
    if (torch.linalg.vector_norm(center, dim=-1)[valid] == 0).any():
        raise ValueError("Cosine drift needs a nonzero original expected embedding.")
    vector = embedding[masked_ids.masked_fill(~valid, 0)]
    drift = (1 - F.cosine_similarity(vector, center, dim=-1)).masked_fill(~valid, 0)
    return drift.sum(dim=-1).mean(dim=-1)


def vmf_constants(dimension, concentration, *, nodes=96):
    """Compute log C_d and A_d by Gauss–Legendre quadrature in polar angle."""
    if dimension < 2 or not isinstance(dimension, int) or nodes < 4:
        raise ValueError("Use dimension at least two and at least four quadrature nodes.")
    kappa = torch.as_tensor(concentration, dtype=torch.float64)
    if not (kappa.isfinite() & (kappa >= 0)).all():
        raise ValueError("Concentrations must be finite and nonnegative.")
    n = torch.arange(1, nodes, dtype=kappa.dtype, device=kappa.device)
    diagonal = n / (4 * n.square() - 1).sqrt()
    x, vectors = torch.linalg.eigh(diagonal.diag(1) + diagonal.diag(-1))
    theta = (x + 1) * (math.pi / 2)
    masses = (vectors[0].square() * math.pi).log() + (dimension - 2) * theta.sin().log()
    logits = masses + kappa.unsqueeze(-1) * theta.cos()
    log_area = math.log(2) + (dimension - 1) * math.log(math.pi) / 2 - math.lgamma((dimension - 1) / 2)
    return -log_area - logits.logsumexp(dim=-1), (logits.softmax(dim=-1) * theta.cos()).sum(dim=-1)


def vmf_kl(mean_masked, mean_original, dimension, concentration, *, nodes=96):
    _, length = vmf_constants(dimension, concentration, nodes=nodes)
    dot = (mean_masked * mean_original).sum(dim=-1)
    return concentration * length * (1 - dot)


def vmf_log_density(point, mean_direction, concentration, *, nodes=96):
    """Directional vMF log density with respect to surface area on the unit sphere."""
    if point.shape[-1] != mean_direction.shape[-1]:
        raise ValueError("Points and mean directions must share a sphere dimension.")
    kappa = torch.as_tensor(concentration, device=point.device, dtype=torch.float64)
    normalizer, _ = vmf_constants(point.shape[-1], kappa, nodes=nodes)
    return normalizer + kappa * (point * mean_direction).sum(dim=-1)


def spherical_mean_drift(mean_masked, mean_original, mean_length):
    return 1 - mean_length * (mean_masked * mean_original).sum(dim=-1)

def mixed_score(epistemic, aleatoric, weight=0.05):
    if not 0 <= weight <= 1:
        raise ValueError("The mixing weight must be in [0,1].")
    return weight * epistemic + (1 - weight) * aleatoric


def logit_energy_scale(before, after):
    if before.shape != after.shape or before.shape[-1] < 2:
        raise ValueError("Compare aligned logits for at least two tokens.")
    top = before.topk(2, dim=-1)
    gap = top.values[..., 0] - top.values[..., 1]
    shifts = (before - after).abs().gather(-1, top.indices[..., :1]).squeeze(-1)
    return shifts.median(), gap.median()


def alternative_distances(original, masked):
    center = (original + masked) / 2
    return ((original - masked).square().sum(dim=-1), entropy(center) - (entropy(original) + entropy(masked)) / 2,
            kl(original, masked), kl(masked, original))


def adaptive_resolution(uncertainty, low, high, *, cutoff):
    if type(low) is not int or type(high) is not int or not 0 < low <= high:
        raise ValueError("Use positive image resolutions in increasing order.")
    return torch.where(uncertainty <= cutoff, low, high)
