"""Tensor kernels for expansion, truncation and ratio-controlled interpolation."""

from collections.abc import Callable, Sequence

import torch
from torch.nn import functional as F


UNION_RATIOS = (0.02, 0.04, 0.96, 0.98)
INTERSECTION_RATIOS = (0.01, 0.02, 0.03, 0.04, 0.05)


def slot_indices(source: int, target: int, *, group_width: int = 1, device=None):
    """Equation (13), with contiguous coordinates when each slot is a whole head."""
    if group_width <= 0 or source <= 0 or target < source:
        raise ValueError("Require 0 < source <= target and a positive group width.")
    if source % group_width or target % group_width:
        raise ValueError("Axis sizes must be multiples of the group width.")
    groups = torch.arange(source // group_width, device=device)
    slots = groups * (target // group_width) // (source // group_width)
    within_head = torch.arange(group_width, device=device)
    return (slots[:, None] * group_width + within_head).flatten()


def expand_tensor(tensor: torch.Tensor, shape: Sequence[int], *,
                  group_widths: Sequence[int] | None = None, scale: float = 1.0,
                  fill: float = 0.0):
    """Expand semantic axes. Set fill to one for newly added normalization scales."""
    group_widths = (1,) * tensor.ndim if group_widths is None else group_widths
    if len(shape) != tensor.ndim or len(group_widths) != tensor.ndim:
        raise ValueError("Source, target and grouping must have the same tensor rank.")
    if tensor.ndim == 0:
        return scale * tensor
    indices = [
        slot_indices(old, new, group_width=group, device=tensor.device)
        for old, new, group in zip(tensor.shape, shape, group_widths, strict=True)
    ]
    expanded = tensor.new_full(tuple(shape), fill)
    expanded[torch.meshgrid(*indices, indexing="ij")] = scale * tensor
    return expanded


def truncate_prefix(tensor: torch.Tensor, shape: Sequence[int], *, fallback=None):
    """Copy the overlapping prefix (20) into the target shape."""
    if len(shape) != tensor.ndim or any(size < 0 for size in shape):
        raise ValueError("Provide one nonnegative target size per source axis.")
    slices = tuple(slice(0, min(old, new)) for old, new in zip(tensor.shape, shape, strict=True))
    if all(new <= old for old, new in zip(tensor.shape, shape, strict=True)):
        return tensor[slices].clone()
    if fallback is None or tuple(fallback.shape) != tuple(shape):
        raise ValueError("Unmatched entries require a fallback tensor of the target shape.")
    result = fallback.clone()
    result[slices] = tensor[slices].to(result)
    return result


def interpolate(a: torch.Tensor, b: torch.Tensor, ratio: float):
    if a.shape != b.shape or not 0 <= ratio <= 1:
        raise ValueError("Interpolation requires matching shapes and a ratio in [0, 1].")
    return torch.lerp(a, b.to(a), ratio)


def select_checkpoint(build: Callable, loss: Callable, ratios: Sequence[float]):
    """Return the minimizing ratio and checkpoint, with ties in grid order."""
    best = None
    for ratio in ratios:
        checkpoint = build(ratio)
        value = float(loss(checkpoint))
        if best is None or value < best[0]:
            best = (value, ratio, checkpoint)
    if best is None:
        raise ValueError("The ratio grid must be nonempty.")
    return best[1], best[2]


def width_norm_scale(source: int, target: int):
    if not 0 < source <= target:
        raise ValueError("Require 0 < source <= target.")
    return (source / target) ** 0.5


def swiglu_mlp(x, gate, up, down):
    return F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)


def layer_norm(x, gamma, beta, epsilon):
    return F.layer_norm(x, gamma.shape, gamma, beta, epsilon)


def rms_norm(x, gamma, epsilon):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + epsilon) * gamma


def matched_noise(reference, noise):
    if reference.shape != noise.shape:
        raise ValueError("The reference perturbation and noise must have matching shapes.")
    norm = torch.linalg.vector_norm(noise)
    if norm == 0:
        return torch.zeros_like(reference)
    return noise * (torch.linalg.vector_norm(reference) / norm)
