"""Factor-space alignment and paired evaluation for the TwistedMerge audits."""

from dataclasses import dataclass
from itertools import combinations
import math

import torch

from .algebra import nearest_unitary, relative_operator_error
from .merging import adapter_gauge, dense_merge, determination_score
from .twisted import path_transport


def whiten_factors(b, a, *, floor=1e-12):
    """Use Q = (B* B)^(-1/2) and apply the existing gauge change."""
    if floor < 0 or not math.isfinite(floor):
        raise ValueError("The Gram eigenvalue floor must be finite and nonnegative.")
    value, vector = torch.linalg.eigh(b.mH @ b)
    if not (value > floor).all():
        raise torch.linalg.LinAlgError("LoRA B has deficient or ill-conditioned Gram matrix.")
    whitening = (vector * value.rsqrt().unsqueeze(-2)) @ vector.mH
    return adapter_gauge(b, a, whitening)


def orthogonal_transitions(b):
    """Fit G_ij = polar(B_i* B_j) from already whitened factors."""
    return {(i, j): nearest_unitary(b[i].mH @ b[j]) for i in range(len(b)) for j in range(len(b)) if i != j}


def synchronize_rank_maps(transitions, count, *, anchor=0, anchor_weight=10.0):
    """Least-squares solve for R_i ≈ G_ij R_j with a weighted anchor R_a ≈ I."""
    if not transitions or not 0 <= anchor < count or not 0 < anchor_weight < math.inf:
        raise ValueError("Supply transitions and a finite positive anchor weight.")
    first = next(iter(transitions.values()))
    if first.ndim != 2 or not first.shape[0] or first.shape[0] != first.shape[1]:
        raise ValueError("Rank-space transitions must be nonempty square matrices.")
    width = first.shape[0]
    eye = torch.eye(width, device=first.device, dtype=first.dtype)
    rows = []
    for (i, j), matrix in transitions.items():
        if not 0 <= i < count or not 0 <= j < count or matrix.shape != eye.shape:
            raise ValueError("Every transition must align two of the supplied adapter charts.")
        if i != j:
            row = first.new_zeros(width, count * width)
            row[:, i * width:(i + 1) * width] = eye
            row[:, j * width:(j + 1) * width] = -matrix
            rows.append(row)
    if not rows:
        raise ValueError("Synchronization requires at least one transition between different charts.")
    final = first.new_zeros(width, count * width)
    final[:, anchor * width:(anchor + 1) * width] = anchor_weight * eye
    design = torch.cat((*rows, final))
    target = first.new_zeros(design.shape[0], width)
    target[-width:] = anchor_weight * eye
    result = torch.linalg.lstsq(design, target).solution.reshape(count, width, width)
    if not result.isfinite().all() or (torch.linalg.matrix_rank(result) != width).any():
        raise torch.linalg.LinAlgError("Synchronization produced a singular alignment map.")
    return result


def cycle_defects(transitions, count):
    """Maximum normalized Frobenius and eigenvalue deviations from the identity."""
    frobenius, spectral = 0.0, 0.0
    for i, j, k in combinations(range(count), 3):
        cycle = path_transport(transitions, (i, j, k, i))
        if not cycle.isfinite().all():
            return math.inf, math.inf
        eye = torch.eye(cycle.shape[0], device=cycle.device, dtype=cycle.dtype)
        frobenius = max(frobenius, float(relative_operator_error(cycle, eye)))
        spectral = max(spectral, float((torch.linalg.eigvals(cycle) - 1).abs().max()))
    return frobenius, spectral


def canonical_svd_factors(matrix, rank):
    """Split singular values equally and fix each column's sign or complex phase."""
    if matrix.ndim != 2 or not 0 < rank <= min(matrix.shape):
        raise ValueError("The requested rank must fit the effective update.")
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    u, s, vh = u[:, :rank], s[:rank].sqrt(), vh[:rank]
    columns = torch.arange(rank, device=matrix.device)
    pivots = u[u.abs().argmax(dim=0), columns]
    phase = pivots / pivots.abs()
    return u * (s * phase.conj()), (s * phase)[:, None] * vh


@dataclass(frozen=True)
class FactorMerge:
    b: torch.Tensor
    a: torch.Tensor
    decision: str
    cycle_frobenius: float = 0.0
    cycle_spectral: float = 0.0


def merge_adapter_factors(b, a, *, method="global", anchor=0, cycle_tolerance=5e-2, oracle_gauges=None):
    """Choose one of the source's factor-space, dense or oracle controls."""
    if (b.ndim != 3 or a.ndim != 3 or a.shape[0] != b.shape[0] or a.shape[1] != b.shape[2]
            or min(b.shape) == 0 or not a.shape[2]):
        raise ValueError("Supply matching nonempty stacks of B and A factors.")
    if not 0 <= anchor < b.shape[0] or not 0 <= cycle_tolerance < math.inf:
        raise ValueError("The reference and cycle tolerance must be valid.")
    rank = a.shape[1]
    if method == "naive":
        return FactorMerge(b.mean(0), a.mean(0), "factor average")
    if method == "dense":
        return FactorMerge(*canonical_svd_factors(dense_merge(b, a), rank), "dense mean and SVD")
    if method == "canonical":
        pairs = tuple(canonical_svd_factors(left @ right, rank) for left, right in zip(b, a))
        return FactorMerge(*(torch.stack(bank).mean(0) for bank in zip(*pairs)), "canonical factor average")
    if method == "oracle":
        if oracle_gauges is None:
            raise ValueError("Oracle alignment needs the actual planted gauges.")
        left, right = adapter_gauge(b, a, torch.linalg.inv(oracle_gauges))
        return FactorMerge(left.mean(0), right.mean(0), "inverse planted gauges")
    if method not in ("pairwise", "global", "cycle"):
        raise ValueError("Unknown factor merge method.")
    if b.shape[0] == 1:
        return FactorMerge(b[0], a[0], "single chart")
    try:
        whitened, right = whiten_factors(b, a)
        transitions = orthogonal_transitions(whitened)
        frobenius, spectral = cycle_defects(transitions, b.shape[0])
        if method == "cycle" and max(frobenius, spectral) > cycle_tolerance:
            return FactorMerge(*canonical_svd_factors(dense_merge(b, a), rank), "cycle gate: dense SVD",
                               frobenius, spectral)
        if method == "pairwise":
            eye = torch.eye(rank, dtype=b.dtype, device=b.device)
            maps = torch.stack([transitions.get((i, anchor), eye) for i in range(len(b))])
        else:
            maps = synchronize_rank_maps(transitions, len(b), anchor=anchor)
        left, right = adapter_gauge(whitened, right, maps)
    except torch.linalg.LinAlgError:
        if method != "cycle":
            raise
        return FactorMerge(*canonical_svd_factors(dense_merge(b, a), rank), "alignment failure: dense SVD")
    return FactorMerge(left.mean(0), right.mean(0), method + " factor synchronization", frobenius, spectral)


def paired_group_bootstrap(candidate, baseline, groups, *, samples=1000, level=0.95, generator=None):
    """Resample the independent checkpoint groups, each weighted equally."""
    if (candidate.ndim != 1 or candidate.shape != baseline.shape or candidate.shape != groups.shape
            or not candidate.numel() or groups.dtype != torch.long):
        raise ValueError("Supply paired scalar measurements and their checkpoint group IDs.")
    if not isinstance(samples, int) or samples < 1 or not 0 < level < 1:
        raise ValueError("Supply a positive bootstrap sample count and a probability in (0,1).")
    _, indices, counts = groups.unique(return_inverse=True, return_counts=True)
    difference = (candidate - baseline).to(torch.float64)
    means = difference.new_zeros(len(counts)).scatter_add_(0, indices, difference) / counts
    picks = torch.randint(len(means), (samples, len(means)), device=means.device, generator=generator)
    replications = means[picks].mean(-1)
    margin = (1 - level) / 2
    interval = replications.quantile(replications.new_tensor([margin, 1 - margin]))
    return means.mean(), interval


def leave_setting_out_score(features, target, settings):
    """Predict each setting with a linear fit using only the other settings."""
    if (features.ndim != 2 or not features.shape[0] or target.shape != features.shape[:1]
            or settings.shape != target.shape or settings.unique().numel() < 2):
        raise ValueError("A held-out prediction needs aligned observations from at least two settings.")
    design = torch.cat((features.new_ones((len(features), 1)), features), dim=1)
    predicted = torch.empty_like(target)
    for held in settings.unique():
        test = settings == held
        weight = torch.linalg.pinv(design[~test]) @ target[~test]
        predicted[test] = design[test] @ weight
    return determination_score(target, predicted), predicted


def observed_rate(event, *, selected=None):
    """Fraction of the selected evaluation cases for which the event occurred."""
    if event.dtype != torch.bool or (
        selected is not None and (selected.dtype != torch.bool or selected.shape != event.shape)
    ):
        raise ValueError("Provide a Boolean event and an optional aligned selection mask.")
    values = event if selected is None else event[selected]
    return float(values.to(torch.float64).mean()) if values.numel() else None


def negative_face_rate(negative_faces):
    """Raw fraction of negative μ₂ coefficients over comparison faces."""
    return observed_rate(negative_faces)


def alignment_work(complex_, per_edge, per_triangle):
    return len(complex_.edges) * per_edge + len(complex_.faces) * per_triangle


def validation_work(candidates, per_candidate):
    return len(candidates) * per_candidate
