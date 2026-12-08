"""Essential subspace decomposition, polar merging and polarized scaling."""

from collections.abc import Hashable, Mapping, Sequence

import torch


def _linalg_tensor(tensor):
    return tensor.float() if tensor.dtype in (torch.float16, torch.bfloat16) else tensor


def activation_shifts(proxy, update):
    return proxy @ update.mT


def covariance(shifts: torch.Tensor, *, center: bool = True):
    if shifts.ndim != 2 or not shifts.shape[0]:
        raise ValueError("Provide a nonempty matrix of output shifts.")
    if center:
        shifts = shifts - shifts.mean(0)
    return shifts.mT @ shifts / shifts.shape[0]


def factorize(update: torch.Tensor, proxy: torch.Tensor, rank: int, *, center=True):
    """Return the first k PCA directions, their coordinates and their eigenvalues."""
    if update.ndim != 2 or proxy.ndim != 2 or update.shape[1] != proxy.shape[1]:
        raise ValueError("The update and proxy must be matrices with the same input width.")
    if not 0 <= rank <= update.shape[0]:
        raise ValueError("Rank must be between zero and the output dimension.")
    update = _linalg_tensor(update)
    shifts = activation_shifts(proxy.to(update), update)
    values, basis = torch.linalg.eigh(covariance(shifts, center=center))
    basis = basis.flip(-1)[:, :rank]
    return basis, basis.mT @ update, values.flip(0)[:rank].clamp_min(0)


def svd_expected_error(proxy, discarded_singular_values, discarded_right_rows):
    coeff = proxy @ discarded_right_rows.mT
    return (coeff.square().mean(0) * discarded_singular_values.square()).sum()


def esd_error_terms(proxy, update, discarded_basis):
    """Return the sum of discarded variances and the squared discarded mean."""
    coeff = activation_shifts(proxy, update) @ discarded_basis
    return coeff.var(0, unbiased=False).sum(), coeff.mean(0).square().sum()


def polar_factor(matrix):
    left, _, right_rows = torch.linalg.svd(_linalg_tensor(matrix), full_matrices=False)
    return left @ right_rows


def polarization(norms, exponent=2.0):
    average = norms.mean()
    return (norms / torch.where(average > 0, average, 1.0)).pow(exponent)


def merge_layer(updates: Sequence[torch.Tensor], proxies: Sequence[torch.Tensor], *,
                rank: int | None = None, eigenvalue_weighting: bool = True, exponent=2.0):
    """Equations (5)–(16) through the inter-task and input-dimension scaling."""
    if not updates or len(updates) != len(proxies):
        raise ValueError("Provide a proxy for each expert update.")
    first = updates[0]
    if first.ndim != 2 or any(u.shape != first.shape for u in updates):
        raise ValueError("All updates must have one common matrix shape.")
    rank = first.shape[0] // len(updates) if rank is None else rank
    if not 0 <= rank <= first.shape[0]:
        raise ValueError("Rank must be between zero and the output dimension.")
    if rank == 0:
        return torch.zeros_like(first)
    factors = [factorize(u, p, rank) for u, p in zip(updates, proxies, strict=True)]
    coords = [coord for _, coord, _ in factors]
    scales = polarization(torch.stack([torch.linalg.matrix_norm(a) for a in coords]), exponent)
    a_cat = torch.cat([scale * a for scale, a in zip(scales, coords, strict=True)], dim=0)
    a_cat = a_cat * polarization(torch.linalg.vector_norm(a_cat, dim=0), exponent)
    p_cat = torch.cat([basis for basis, _, _ in factors], dim=1)
    if eigenvalue_weighting:
        values = torch.cat([eigs for _, _, eigs in factors])
        p_cat = p_cat * values
        a_cat = a_cat * values[:, None]
    if not torch.count_nonzero(a_cat):
        return torch.zeros_like(first)
    return polar_factor(p_cat) @ polar_factor(a_cat)


def finalize_layers(base: Mapping[str, torch.Tensor], updates: Mapping[str, torch.Tensor],
                    layer_types: Mapping[str, Hashable], alpha: float, *, exponent=2.0):
    """Scale norms within each layer type before applying the common alpha."""
    groups = {}
    for layer in updates:
        groups.setdefault(layer_types[layer], []).append(layer)
    result = dict(base)
    for group in groups.values():
        norms = torch.stack([torch.linalg.matrix_norm(updates[key]) for key in group])
        for key, weight in zip(group, polarization(norms, exponent), strict=True):
            result[key] = (base[key] + alpha * weight * updates[key]).to(base[key])
    return result


def average_nonmatrix(experts):
    return torch.stack(list(experts)).mean(0)


def retained_energy(spectrum, rank, *, singular_values=False):
    energy = spectrum.square() if singular_values else spectrum
    total = energy.sum()
    return energy[:rank].sum() / torch.where(total != 0, total, 1.0)
