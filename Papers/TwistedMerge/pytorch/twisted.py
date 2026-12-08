"""Finite cochain diagnostics and conservative central certification."""

from dataclasses import dataclass
from enum import Enum
from itertools import combinations, product
import math

import torch


@dataclass(frozen=True)
class ComparisonComplex:
    """Ordered simplices with every proper nonempty face present."""

    vertices: tuple[int, ...]
    edges: tuple[tuple[int, int], ...]
    faces: tuple[tuple[int, int, int], ...]
    tetrahedra: tuple[tuple[int, int, int, int], ...] = ()

    def __post_init__(self):
        vertices = tuple(self.vertices)
        if tuple(sorted(set(vertices))) != vertices:
            raise ValueError("Provide unique vertices in increasing order.")
        previous = {(i,) for i in vertices}
        for name, size in (("edges", 2), ("faces", 3), ("tetrahedra", 4)):
            simplices = tuple(tuple(s) for s in getattr(self, name))
            if len(set(simplices)) != len(simplices) or any(
                len(s) != size or tuple(sorted(set(s))) != s
                or any(sub not in previous for sub in combinations(s, size - 1))
                for s in simplices
            ):
                raise ValueError(f"{name} must be unique, oriented and closed under faces.")
            object.__setattr__(self, name, simplices)
            previous = set(simplices)
        object.__setattr__(self, "vertices", vertices)

    @classmethod
    def freeze(cls, vertices, availability_score, thresholds, has_context):
        """Freeze the availability rule on construction data before fitting the edges."""
        pool = tuple(sorted(set(vertices)))
        strata = []
        previous = None
        for size in range(1, 5):
            current = tuple(
                s for s in combinations(pool, size)
                if (previous is None or all(sub in previous for sub in combinations(s, size - 1)))
                and has_context(s) and availability_score(s) >= thresholds[size - 1]
            )
            strata.append(current)
            previous = set(current)
        return cls(tuple(v[0] for v in strata[0]), *strata[1:])


def incidence_matrices(complex_, *, device=None, dtype=torch.float64):
    """Return δ1 and δ2 in the stored orders of the edges, faces and tetrahedra."""
    def boundary(lower, upper):
        coordinates = {s: i for i, s in enumerate(lower)}
        matrix = torch.zeros((len(upper), len(lower)), device=device, dtype=dtype)
        for row, simplex in enumerate(upper):
            for i in range(len(simplex)):
                sub = simplex[:i] + simplex[i + 1:]
                matrix[row, coordinates[sub]] = (-1) ** i
        return matrix

    return boundary(complex_.edges, complex_.faces), boundary(complex_.faces, complex_.tetrahedra)


def euclidean_defect(complex_, cochain, *, rms=False):
    """Return distance to im δ1 and a least-norm real edge correction."""
    if cochain.ndim != 1 or cochain.numel() != len(complex_.faces) or not cochain.is_floating_point():
        raise ValueError("Provide one real coefficient per face.")
    if not cochain.numel() or not cochain.isfinite().all():
        raise ValueError("The real defect requires nonempty, finite face data.")
    work = cochain.to(torch.float64)
    boundary, _ = incidence_matrices(complex_, device=work.device, dtype=work.dtype)
    edge = torch.linalg.pinv(boundary) @ work
    residual = torch.linalg.vector_norm(work - boundary @ edge)
    return (residual / math.sqrt(work.numel()) if rms else residual), edge


def mu2_edge_witness(complex_, negative_faces):
    """Solve δ1 b = c over F2. Return an edge cochain or None for inconsistency."""
    if negative_faces.dtype != torch.bool or negative_faces.shape != (len(complex_.faces),):
        raise ValueError("Provide one Boolean negative-sign flag per face.")
    d1, _ = incidence_matrices(complex_, dtype=torch.int64)
    matrix = torch.cat((d1.remainder(2).bool(), negative_faces.cpu()[:, None]), dim=1)
    pivots = []
    row = 0
    for col in range(len(complex_.edges)):
        candidates = matrix[row:, col].nonzero().flatten()
        if not candidates.numel():
            continue
        pivot = row + int(candidates[0])
        matrix[[row, pivot]] = matrix[[pivot, row]]
        affected = matrix[:, col].clone()
        affected[row] = False
        matrix[affected] ^= matrix[row]
        pivots.append(col)
        row += 1
        if row == matrix.shape[0]:
            break
    if matrix[row:, -1].any():
        return None
    solution = matrix.new_zeros(len(complex_.edges))
    solution[pivots] = matrix[:row, -1]
    return solution.to(negative_faces.device)


def _oriented(observed, i, j):
    if (i, j) in observed:
        return observed[i, j]
    return torch.linalg.inv(observed[j, i])


def _relative_frobenius(matrix):
    return torch.linalg.matrix_norm(matrix, ord="fro") / math.sqrt(matrix.shape[-1])


def matrix_residuals(complex_, observed, projected=None):
    """Return raw inverse, projection and path-ordered triangle residuals."""
    if not complex_.edges:
        return None, None, {}
    edges = complex_.edges
    first = _oriented(observed, *edges[0])
    if first.ndim != 2 or not first.shape[0] or first.shape[0] != first.shape[1]:
        raise ValueError("Transitions must be nonempty square matrices.")
    ident = torch.eye(first.shape[0], dtype=first.dtype, device=first.device)
    inverse, projection = [], []
    for i, j in edges:
        forward = _oriented(observed, i, j)
        reverse = _oriented(observed, j, i)
        fit = forward if projected is None else _oriented(projected, i, j)
        inverse.append(_relative_frobenius(reverse @ forward - ident))
        projection.append(_relative_frobenius(forward - fit))

    def fitted(i, j):
        if projected is None:
            return _oriented(observed, i, j)
        return _oriented(projected, i, j) if i < j else torch.linalg.inv(_oriented(projected, j, i))

    triangles = {
        (i, j, k): fitted(i, j) @ fitted(j, k) @ fitted(k, i)
        for i, j, k in complex_.faces
    }
    return _rms(torch.stack(inverse)), _rms(torch.stack(projection)), triangles


def _rms(values):
    return float(values.square().mean().sqrt()) if values.numel() else 0.0


def _roots(order, prototype):
    phases = 2 * math.pi * torch.arange(order, dtype=torch.float64, device=prototype.device) / order
    return torch.polar(torch.ones_like(phases), phases)


def _nearest_central(residuals, order):
    matrices = torch.stack(tuple(residuals.values()))
    units = _roots(order, matrices)
    identity = torch.eye(matrices.shape[-1], dtype=units.dtype, device=units.device)
    distances = _relative_frobenius(matrices[:, None] - units[:, None, None] * identity)
    centrality, coset = distances.min(dim=1)
    return _rms(centrality), coset


def _cyclic_defect(complex_, exponents, order, max_states):
    """Minimize RMS coefficient-chord distance over finite edge cochains, if tractable."""
    if order == 2 and mu2_edge_witness(complex_, exponents.bool()) is not None:
        return 0.0
    edges = len(complex_.edges)
    if order ** edges > max_states:
        return None
    d1, _ = incidence_matrices(complex_, dtype=torch.int64)
    target = exponents.cpu()
    states = torch.tensor(list(product(range(order), repeat=edges)), dtype=torch.int64)
    residues = (states @ d1.T - target).remainder(order).to(torch.float64)
    return float((2 * (math.pi * residues / order).sin()).square().mean(dim=1).min().sqrt())


def _cyclic_closure(complex_, exponents, order):
    _, d2 = incidence_matrices(complex_, dtype=torch.int64)
    residue = (d2 @ exponents.cpu()).remainder(order).to(torch.float64)
    return _rms(2 * (math.pi * residue / order).sin())


def cyclic_cochain_diagnostics(complex_, exponents, order, *, max_states=65536):
    """Return closure and distance diagnostics for preidentified cyclic coefficients."""
    if (
        not isinstance(order, int) or order <= 0 or exponents.dtype != torch.long
        or exponents.shape != (len(complex_.faces),) or not exponents.numel()
        or not ((0 <= exponents) & (exponents < order)).all()
    ):
        raise ValueError("Provide one residue in [0, order) for each face of a nonempty comparison.")
    return _cyclic_closure(complex_, exponents, order), _cyclic_defect(complex_, exponents, order, max_states)


class Status(str, Enum):
    TRIVIAL = "trivial"
    NONTRIVIAL = "nontrivial on K"
    UNCERTIFIED = "uncertified"


@dataclass(frozen=True)
class Thresholds:
    inverse: float
    projection: float
    centrality: float
    closure: float
    trivial: float
    nontrivial: float

    def __post_init__(self):
        values = (self.inverse, self.projection, self.centrality, self.closure, self.trivial, self.nontrivial)
        if not all(math.isfinite(x) and x >= 0 for x in values) or self.trivial >= self.nontrivial:
            raise ValueError("Require finite nonnegative tolerances and trivial < nontrivial.")


@dataclass(frozen=True)
class Certificate:
    status: Status = Status.UNCERTIFIED
    reason: str = "no confirmed coefficient system"
    inverse: float | None = None
    projection: float | None = None
    centrality: float | None = None
    closure: float | None = None
    bounds: tuple[float, float] | None = None


def confidence_bounds(estimate, radius):
    if not math.isfinite(radius) or not math.isfinite(estimate) or min(estimate, radius) < 0:
        raise ValueError("A defect and its confidence radius must be finite and nonnegative.")
    return max(0.0, estimate - radius), estimate + radius


def margin_decision(bounds, a, b):
    lower, upper = bounds
    if upper <= a:
        return Status.TRIVIAL
    if lower >= b:
        return Status.NONTRIVIAL
    return Status.UNCERTIFIED


def certify_cyclic(complex_, observed, thresholds, radius, *, order=None, projected=None, max_states=65536):
    """Certify against a prespecified μ_order group and a caller-supplied confidence radius."""
    confidence_bounds(0, radius)
    if order is not None and (not isinstance(order, int) or order <= 0):
        raise ValueError("The coefficient order must be a positive integer.")
    inverse, projection, triangles = matrix_residuals(complex_, observed, projected)
    data = {"inverse": inverse, "projection": projection}
    if not triangles:
        return Certificate(reason="no comparison faces", **data)
    if order is None:
        return Certificate(**data)
    if not inverse <= thresholds.inverse or not projection <= thresholds.projection:
        return Certificate(reason="edge diagnostics exceed tolerance", **data)
    if any(not matrix.isfinite().all() for matrix in triangles.values()):
        return Certificate(reason="triangle residual is nonfinite", **data)
    centrality, exponents = _nearest_central(triangles, order)
    data["centrality"] = centrality
    if not centrality <= thresholds.centrality:
        return Certificate(reason="residual is outside the chosen center", **data)
    closure = _cyclic_closure(complex_, exponents, order)
    data["closure"] = closure
    if not closure <= thresholds.closure:
        return Certificate(reason="projected cochain fails closure", **data)
    defect = _cyclic_defect(complex_, exponents, order, max_states)
    if defect is None:
        return Certificate(reason="finite coboundary search budget exceeded", **data)
    bounds = confidence_bounds(defect, radius)
    status = margin_decision(bounds, thresholds.trivial, thresholds.nontrivial)
    return Certificate(status, "checked all gates" if status != Status.UNCERTIFIED else "insufficient margin",
                       bounds=bounds, **data)


def triangle_error_bound(matrix_bound, edge_error):
    return 3 * matrix_bound ** 2 * edge_error + 3 * matrix_bound * edge_error ** 2 + edge_error ** 3


def synchronize_tree(complex_, observed, *, root, trusted_edges=None):
    """Fit chart gauges on a supplied connected spanning subgraph and return flat transports."""
    edges = complex_.edges if trusted_edges is None else tuple(trusted_edges)
    if not edges or root not in complex_.vertices:
        raise ValueError("Supply a root and a connected comparison graph.")
    if not set(edges).issubset(complex_.edges):
        raise ValueError("Trusted edges must belong to the comparison graph.")
    first = _oriented(observed, *edges[0])
    gauge = {root: torch.eye(first.shape[0], dtype=first.dtype, device=first.device)}
    while len(gauge) < len(complex_.vertices):
        before = len(gauge)
        for i, j in edges:
            if (i in gauge) != (j in gauge):
                source, target = (i, j) if i in gauge else (j, i)
                gauge[target] = gauge[source] @ _oriented(observed, source, target)
        if len(gauge) == before:
            raise ValueError("The supplied edges do not connect the comparison vertices.")
    return {(i, j): torch.linalg.solve(gauge[i], gauge[j]) for i, j in complex_.edges}
