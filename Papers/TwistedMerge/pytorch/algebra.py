"""Finite Weyl algebra, certified rank arithmetic and operator diagnostics."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import islice, permutations, product
import math

import torch


def _coordinate_table(order, pairs, device):
    if not isinstance(order, int) or not isinstance(pairs, int) or order < 1 or pairs < 1:
        raise ValueError("The phase order and number of pairs must be positive integers.")
    size = order ** pairs
    strides = torch.tensor([order ** i for i in range(pairs - 1, -1, -1)], device=device)
    coordinates = (torch.arange(size, device=device)[:, None] // strides).remainder(order)
    return coordinates, strides


def weyl_multiplier(order, y, x_next):
    """The scalar ζ^(y ⋅ x_next) on one separable finite Weyl system."""
    if not isinstance(order, int) or order < 1 or y.shape != x_next.shape or not y.ndim:
        raise ValueError("Provide a positive order and matching coordinate arrays.")
    phase = (y * x_next).sum(-1).remainder(order).to(torch.float64) * (2 * math.pi / order)
    return torch.polar(torch.ones_like(phase), phase)


def weyl_to_matrix(coefficients, order, pairs):
    """Use M[t,s] = sum_y f[t-s,y] ζ^(y ⋅ s), in lexicographic coordinates."""
    coordinates, strides = _coordinate_table(order, pairs, coefficients.device)
    size = coordinates.shape[0]
    if coefficients.shape != (size, size):
        raise ValueError("Weyl coefficients must be a d^m by d^m array.")
    shifts = ((coordinates[:, None] - coordinates[None, :]).remainder(order) * strides).sum(-1)
    if order == 1:
        return coefficients.to(torch.complex128)
    axes = tuple(range(1, pairs + 1))
    frequency = coefficients.to(torch.complex128).reshape((size,) + (order,) * pairs)
    samples = torch.fft.ifftn(frequency, dim=axes, norm="forward").reshape(size, size)
    return samples[shifts, torch.arange(size, device=coefficients.device)]


def matrix_to_weyl(matrix, order, pairs):
    """Inverse Weyl transform, with the reciprocal factor d^(-m)."""
    coordinates, strides = _coordinate_table(order, pairs, matrix.device)
    size = coordinates.shape[0]
    if matrix.shape != (size, size):
        raise ValueError("The matrix dimension must equal the projective index d^m.")
    if order == 1:
        return matrix.to(torch.complex128)
    targets = ((coordinates[:, None] + coordinates[None, :]).remainder(order) * strides).sum(-1)
    samples = matrix.to(torch.complex128)[targets, torch.arange(size, device=matrix.device)]
    axes = tuple(range(1, pairs + 1))
    return torch.fft.fftn(samples.reshape((size,) + (order,) * pairs), dim=axes, norm="forward").reshape(size, size)


def twisted_convolution(left, right, order, pairs):
    return matrix_to_weyl(weyl_to_matrix(left, order, pairs) @ weyl_to_matrix(right, order, pairs), order, pairs)


def weyl_period_index(order, pairs):
    if not isinstance(order, int) or not isinstance(pairs, int) or order < 1 or pairs < 1:
        raise ValueError("The phase order and number of pairs must be positive integers.")
    return order, order ** pairs


def finite_period_index(exponents, order, *, max_elements=65536):
    """Period and rank gcd of a prespecified finite alternating pairing."""
    if (not isinstance(order, int) or order < 1 or exponents.ndim != 2 or not exponents.numel()
            or exponents.shape[0] != exponents.shape[1] or exponents.dtype != torch.long):
        raise ValueError("Supply a square long exponent matrix and a positive phase order.")
    matrix = exponents.cpu().remainder(order)
    if (matrix.diag() != 0).any() or ((matrix + matrix.T).remainder(order) != 0).any():
        raise ValueError("The exponent matrix must be alternating modulo the phase order.")
    period = math.lcm(*(order // math.gcd(order, exponent) for exponent in matrix.flatten().tolist()))
    group_size = order ** matrix.shape[0]
    if max_elements is not None and group_size > max_elements:
        return period, None
    elements = product(range(order), repeat=matrix.shape[0])
    radical = 0
    while (block := tuple(islice(elements, 2048))):
        rows = torch.tensor(block, dtype=torch.long)
        radical += int(((rows @ matrix).remainder(order) == 0).all(-1).sum())
    quotient, remainder = divmod(group_size, radical)
    index = math.isqrt(quotient)
    if remainder or index ** 2 != quotient:
        raise ArithmeticError("The quotient by the radical did not have square cardinality.")
    return period, index


def matrix_commutator(left, right):
    """Compute ABA^-1B^-1 using right solves."""
    quotient = torch.linalg.solve(left.mT, (left @ right).mT).mT
    return torch.linalg.solve(right.mT, quotient.mT).mT


def relative_operator_error(left, right):
    error = torch.linalg.matrix_norm(left - right, ord="fro")
    reference = torch.linalg.matrix_norm(right, ord="fro")
    return error / reference.clamp_min(torch.finfo(reference.dtype).tiny)


@dataclass(frozen=True)
class PhaseResiduals:
    centrality: torch.Tensor
    relation: torch.Tensor
    projection: torch.Tensor | None


def phase_relation_residuals(operators, exponents, order, *, observed=None):
    """Measure centrality, the prescribed phase relations and projection fidelity."""
    if (not isinstance(order, int) or order < 1 or operators.ndim != 3 or not operators.shape[0]
            or operators.shape[-1] != operators.shape[-2] or not operators.shape[-1]
            or exponents.shape != (operators.shape[0], operators.shape[0])
            or exponents.dtype != torch.long or not operators.isfinite().all()):
        raise ValueError("Supply square finite operators and their pairwise exponent matrix.")
    comparisons = torch.triu_indices(operators.shape[0], operators.shape[0], 1, device=operators.device)
    i, j = comparisons.unbind(0)
    operator = operators.to(torch.complex128)
    first, second = operator[i], operator[j]
    ab, ba = first @ second, second @ first
    commutators = matrix_commutator(first, second)
    mean_trace = commutators.diagonal(dim1=-2, dim2=-1).mean(-1)
    ident = torch.eye(operators.shape[-1], device=operators.device, dtype=operator.dtype)
    center = mean_trace[:, None, None] * ident
    centrality = relative_operator_error(commutators, center)
    angle = exponents.to(operators.device)[i, j].remainder(order).to(torch.float64) * (2 * math.pi / order)
    coefficient = torch.polar(torch.ones_like(angle), angle)
    relation = relative_operator_error(ab, coefficient[:, None, None] * ba)
    if observed is not None and observed.shape != operators.shape:
        raise ValueError("Projection fidelity compares matching operator arrays.")
    fidelity = None if observed is None else relative_operator_error(operator, observed.to(operator))
    return PhaseResiduals(centrality, relation, fidelity)


@dataclass(frozen=True)
class PhaseFit:
    status: str
    centrality: float
    phase_error: float
    confidence: float
    period: int | None = None
    index: int | None = None


def fit_commutator_phases(operators, *, max_root_order=12, centrality_limit=3e-4, phase_limit=3e-4,
                          confidence_limit=0.25, max_elements=65536):
    """Audit the finite central model before assigning its commutator period and rank index."""
    if (operators.ndim != 3 or operators.shape[0] < 2 or not operators.shape[-1]
            or operators.shape[-1] != operators.shape[-2] or not operators.isfinite().all()):
        raise ValueError("Provide at least two finite square generator matrices.")
    if not isinstance(max_root_order, int) or max_root_order < 1:
        raise ValueError("The largest tested order must be a positive integer.")
    if (not 0 <= centrality_limit < math.inf or not 0 <= phase_limit < math.inf
            or not 0 <= confidence_limit <= 1):
        raise ValueError("Supply finite nonnegative tolerances and a confidence in [0,1].")
    size, width, _ = operators.shape
    i, j = torch.triu_indices(size, size, offset=1, device=operators.device)
    operators = operators.to(torch.complex128)
    try:
        commutators = matrix_commutator(operators[i], operators[j])
    except torch.linalg.LinAlgError:
        return PhaseFit("singular", math.inf, math.inf, 0)
    mean_trace = commutators.diagonal(dim1=-2, dim2=-1).mean(-1)
    eye = torch.eye(width, device=operators.device, dtype=operators.dtype)
    center = mean_trace[:, None, None] * eye
    centrality = float(relative_operator_error(commutators, center).max())
    if not math.isfinite(centrality) or centrality > centrality_limit:
        return PhaseFit("noncentral", centrality, math.inf, 0)

    fractions = sorted({Fraction(n, d) for d in range(1, max_root_order + 1) for n in range(d)})
    angle = torch.tensor([2 * math.pi * value for value in fractions], dtype=torch.float64, device=operators.device)
    roots = torch.polar(torch.ones_like(angle), angle)
    # For equal-norm scalar matrices, nearest-root ordering depends only on the trace.
    facing = (mean_trace[:, None] - roots).abs().argsort(dim=-1, stable=True)[:, :2]
    best = roots[facing[:, 0], None, None] * eye
    error = relative_operator_error(commutators, best)
    confidence = 1.0
    if facing.shape[1] > 1:
        other = roots[facing[:, 1], None, None] * eye
        second_error = relative_operator_error(commutators, other)
        confidence = float(((second_error - error).clamp_min(0) / second_error.clamp_min(1e-12)).min())
    phase_error = float(error.max())
    if not phase_error <= phase_limit or confidence < confidence_limit:
        return PhaseFit("uncertain", centrality, phase_error, confidence)

    phases = [fractions[k] for k in facing[:, 0].tolist()]
    modulus = math.lcm(*(phase.denominator for phase in phases))
    exponents = torch.zeros((size, size), dtype=torch.long, device=operators.device)
    exponents[i, j] = torch.tensor([int(phase * modulus) for phase in phases], device=operators.device)
    exponents[j, i] = -exponents[i, j]
    period, index = finite_period_index(exponents, modulus, max_elements=max_elements)
    status = "finite phase model" if index is not None else "index search budget exceeded"
    return PhaseFit(status, centrality, phase_error, confidence, period, index)


def least_squares_transition(source, target):
    """Fit the right-acting transition from paired observations X T ≈ Y."""
    if source.ndim != 2 or source.shape != target.shape or not source.numel():
        raise ValueError("Supply aligned source and target observations.")
    return torch.linalg.pinv(source) @ target


def nearest_unitary(linear):
    """Polar-factor projection by SVD, using the ambient Frobenius metric."""
    first, _, last = torch.linalg.svd(linear, full_matrices=False)
    return first @ last


def regular_action(table):
    """Return left-regular matrices ρ(g)e_h = e_(g h) from a multiplication table."""
    if table.ndim != 2 or table.dtype != torch.long or not table.shape[0] or table.shape[0] != table.shape[1]:
        raise ValueError("Provide a nonempty square long multiplication table.")
    members = table.shape[0]
    identity = torch.arange(members, device=table.device)
    if not torch.equal(table.sort(-1).values, identity.expand_as(table)):
        raise ValueError("Every row must be a permutation.")
    return torch.nn.functional.one_hot(table, num_classes=members).mT.to(torch.float64)


def group_relation_residual(table, operators):
    """Maximum relative discrepancy of ρ(g)ρ(h) and ρ(gh)."""
    if table.ndim != 2 or not table.numel() or table.dtype != torch.long:
        raise ValueError("Provide a nonempty square group table.")
    members = table.shape[0]
    if (table.shape != (members, members) or operators.ndim != 3 or operators.shape[0] != members or not operators.numel()
            or operators.shape[1] != operators.shape[2] or table.min() < 0 or table.max() >= members):
        raise ValueError("Provide a group table and one matching square operator per element.")
    error = relative_operator_error(operators[:, None] @ operators[None, :], operators[table])
    return float(error.max()) if error.isfinite().all() else math.inf


def dihedral4_table(*, device=None):
    """Ordering (r^i s^j) by j then i, using s r s = r^-1."""
    element = torch.arange(8, device=device)
    i, j = element.remainder(4), element // 4
    left_sign = 1 - 2 * j
    rotation = (i[:, None] + left_sign[:, None] * i[None, :]).remainder(4)
    reflection = (j[:, None] + j[None, :]).remainder(2)
    return rotation + 4 * reflection


def symmetric3_table(*, device=None):
    """The permutation group S3 in lexicographic one-line order."""
    elements = tuple(permutations(range(3)))
    index = {element: i for i, element in enumerate(elements)}
    return torch.tensor([[index[tuple(g[j] for j in h)] for h in elements] for g in elements],
                        device=device, dtype=torch.long)
