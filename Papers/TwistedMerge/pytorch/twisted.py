"""Finite cochain diagnostics and conservative central certification."""

from dataclasses import dataclass
from enum import Enum
from itertools import combinations, islice, permutations, product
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


def alternating_coboundary(lower, upper, *, device=None, dtype=torch.float64):
    """Incidence matrix for ordered simplices, in any two adjacent degrees."""
    coordinates = {s: i for i, s in enumerate(lower)}
    if len(coordinates) != len(lower):
        raise ValueError("Cochain coordinates must be unique.")
    matrix = torch.zeros((len(upper), len(lower)), device=device, dtype=dtype)
    for row, simplex in enumerate(upper):
        for i in range(len(simplex)):
            sub = simplex[:i] + simplex[i + 1:]
            if sub not in coordinates:
                raise ValueError("Each oriented subface must have a cochain coordinate.")
            matrix[row, coordinates[sub]] += (-1) ** i
    return matrix


def incidence_matrices(complex_, *, device=None, dtype=torch.float64):
    """Return δ1 and δ2 in the stored orders of the edges, faces and tetrahedra."""
    return (
        alternating_coboundary(complex_.edges, complex_.faces, device=device, dtype=dtype),
        alternating_coboundary(complex_.faces, complex_.tetrahedra, device=device, dtype=dtype),
    )


def full_cech_delta(cochain, degree):
    """Apply the alternating differential to all tuples, including repetitions."""
    if not 0 <= degree < cochain.ndim or len(set(cochain.shape[:degree + 1])) != 1:
        raise ValueError("Provide one axis of the same size for each tuple position.")
    return sum((-1) ** i * cochain.unsqueeze(i) for i in range(degree + 2))


def full_cech_contraction(cochain, apex):
    """Insert a fixed first vertex in the argument of a positive-degree cochain."""
    if cochain.ndim < 2 or not 0 <= apex < cochain.shape[0]:
        raise ValueError("Provide a positive-degree cochain and a valid first vertex.")
    return cochain[apex]


def multiplicative_coboundary(lower, upper, coefficients):
    """Evaluate the alternating product on finite cochains with nonzero scalar values."""
    if coefficients.shape != (len(lower),) or not coefficients.isfinite().all() or (coefficients == 0).any():
        raise ValueError("Provide one finite nonzero scalar per cochain coordinate.")
    signs = alternating_coboundary(lower, upper, device=coefficients.device, dtype=torch.long)
    if not (coefficients.is_floating_point() or coefficients.is_complex()):
        coefficients = coefficients.to(torch.float64)
    return coefficients.pow(signs).prod(dim=-1)


def restrict_cochain(cochain, source_simplices, target_simplices):
    """Restrict to an included complex, preserving the target's simplex order."""
    if cochain.ndim == 0 or cochain.shape[0] != len(source_simplices):
        raise ValueError("A cochain needs one entry per source simplex.")
    lookup = {face: i for i, face in enumerate(source_simplices)}
    if len(lookup) != len(source_simplices) or any(face not in lookup for face in target_simplices):
        raise ValueError("Restriction needs distinct source simplices containing the target.")
    indices = torch.tensor([lookup[face] for face in target_simplices], device=cochain.device, dtype=torch.long)
    return cochain.index_select(0, indices)


@dataclass(frozen=True)
class BarycentricRefinement:
    complex: ComparisonComplex
    last_vertex: tuple[int, ...]
    face_chain: torch.Tensor

    def pullback(self, source, cochain):
        """Pull back by the last-vertex map, assigning zero to degenerate faces."""
        if cochain.ndim == 0 or cochain.shape[0] != len(source.faces):
            raise ValueError("Provide one coefficient per source face.")
        values = {face: cochain[index] for index, face in enumerate(source.faces)}
        zero = cochain.new_zeros(cochain.shape[1:])
        faces = [tuple(self.last_vertex[i] for i in face) for face in self.complex.faces]
        if not faces:
            return cochain.new_empty((0, *cochain.shape[1:]))
        return torch.stack([values[face] if len(set(face)) == 3 else zero for face in faces])


def barycentric_subdivision(source):
    """Return all simplex flags and the signed subdivision map on two-chains."""
    strata = (tuple((v,) for v in source.vertices), source.edges, source.faces, source.tetrahedra)
    simplices = tuple(face for stratum in strata for face in stratum)
    names = {face: i for i, face in enumerate(simplices)}

    def flag(order):
        return tuple(names[tuple(sorted(order[:i]))] for i in range(1, len(order) + 1))

    flags = {flag(order) for face in simplices for order in permutations(face)}
    by_size = tuple(sorted({sub for chain in flags for sub in combinations(chain, size)})
                    for size in range(2, 5))
    comparison = ComparisonComplex(tuple(range(len(names))), *by_size)
    face_indices = {face: i for i, face in enumerate(comparison.faces)}
    signed_subdivision = torch.zeros((len(source.faces), len(comparison.faces)), dtype=torch.long)
    for i, face in enumerate(source.faces):
        for order in permutations(face):
            inversions = sum(a > b for a, b in combinations(order, 2))
            signed_subdivision[i, face_indices[flag(order)]] = (-1) ** inversions
    return BarycentricRefinement(comparison, tuple(face[-1] for face in simplices), signed_subdivision)


@dataclass(frozen=True)
class Hodge:
    boundary: torch.Tensor
    harmonic: torch.Tensor
    coexact: torch.Tensor
    edge: torch.Tensor
    closure: torch.Tensor


def hodge_decomposition(complex_, cochain):
    """Orthogonal projection onto im δ1, the harmonic space, and im δ2*."""
    if (
        cochain.ndim < 1 or cochain.shape[0] != len(complex_.faces)
        or not cochain.is_floating_point()
    ):
        raise ValueError("Provide one real coefficient per face.")
    if not cochain.numel() or not cochain.isfinite().all():
        raise ValueError("The real defect requires nonempty, finite face data.")
    work = cochain.reshape(len(complex_.faces), -1).to(torch.float64)
    d1, d2 = incidence_matrices(complex_, device=work.device, dtype=work.dtype)
    edge = torch.linalg.pinv(d1) @ work
    boundary = d1 @ edge
    closure = d2 @ work
    coexact = torch.linalg.pinv(d2) @ closure
    trailing = cochain.shape[1:]
    return Hodge(boundary.reshape_as(cochain), (work - boundary - coexact).reshape_as(cochain),
                 coexact.reshape_as(cochain), edge.reshape(len(complex_.edges), *trailing),
                 closure.reshape(len(complex_.tetrahedra), *trailing))


def euclidean_defect(complex_, cochain, *, rms=False):
    """Return distance to im δ1 and a least-norm real edge correction."""
    parts = hodge_decomposition(complex_, cochain)
    residual = torch.linalg.vector_norm(cochain - parts.boundary)
    return (residual / math.sqrt(cochain.shape[0]) if rms else residual), parts.edge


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


def path_transport(observed, path):
    """Multiply transition matrices in the paper's path order."""
    if len(path) < 2:
        raise ValueError("A path needs at least one transition.")
    result = _oriented(observed, path[0], path[1])
    for source, target in zip(path[1:-1], path[2:]):
        result = result @ _oriented(observed, source, target)
    return result


def gauge_changed_edges(observed, gauges):
    return {
        (i, j): torch.linalg.solve(gauges[i], edge @ gauges[j])
        for (i, j), edge in observed.items()
    }


def central_scalar_projection(matrices, *, real=False):
    """Project onto scalar matrices in the normalized Frobenius metric."""
    if matrices.ndim < 2 or not matrices.shape[-1] or matrices.shape[-2] != matrices.shape[-1]:
        raise ValueError("Provide nonempty square matrices to project.")
    if not (matrices.is_floating_point() or matrices.is_complex()):
        matrices = matrices.to(torch.float64)
    diagonal = matrices.diagonal(dim1=-2, dim2=-1)
    scalar = (diagonal.real.to(torch.float64) if real else diagonal).mean(-1)
    eye = torch.eye(matrices.shape[-1], device=matrices.device, dtype=matrices.dtype)
    return scalar, _relative_frobenius(matrices - scalar[..., None, None] * eye)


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


def _forest_complement(complex_):
    """Indices of edges outside a spanning forest. This fixes a zero vertex gauge."""
    component = {v: v for v in complex_.vertices}

    def root(vertex):
        while component[vertex] != vertex:
            vertex = component[vertex]
        return vertex

    free = []
    for index, (i, j) in enumerate(complex_.edges):
        source, target = root(i), root(j)
        if source == target:
            free.append(index)
        else:
            component[target] = source
    return free


def _cyclic_fit(complex_, exponents, order, max_states):
    """Return the exact finite minimum and an edge minimizer, with a work limit."""
    if max_states is not None and (not isinstance(max_states, int) or max_states < 1):
        raise ValueError("The cyclic enumeration limit must be positive or None.")
    if order == 2:
        witness = mu2_edge_witness(complex_, exponents.bool())
        if witness is not None:
            return 0.0, witness.long()
    edges = len(complex_.edges)
    free = _forest_complement(complex_)
    if max_states is not None and order ** len(free) > max_states:
        return None, None
    d1, _ = incidence_matrices(complex_, dtype=torch.int64)
    generators = d1[:, free].T.contiguous()
    target = exponents.cpu()
    states = product(range(order), repeat=len(free))
    best = math.inf
    coefficients = exponents.new_zeros(edges)
    while (block := tuple(islice(states, 2048))):
        rows = torch.tensor(block, dtype=torch.int64)
        residues = (rows @ generators - target).remainder(order).to(torch.float64)
        losses = (2 * (math.pi * residues / order).sin()).square().mean(dim=1)
        index = int(losses.argmin())
        if float(losses[index]) < best:
            best = float(losses[index])
            coefficients[free] = rows[index].to(exponents.device)
        if best == 0:
            break
    return math.sqrt(best), coefficients


def _cyclic_closure(complex_, exponents, order):
    _, d2 = incidence_matrices(complex_, dtype=torch.int64)
    residue = (d2 @ exponents.cpu()).remainder(order).to(torch.float64)
    return _rms(2 * (math.pi * residue / order).sin())


def cyclic_cochain_diagnostics(complex_, exponents, order, *, max_states=65536):
    """Return closure and distance diagnostics for preidentified cyclic coefficients."""
    values = _cyclic_coefficients(complex_, exponents, order)
    defect, _ = _cyclic_fit(complex_, values, order, max_states)
    return _cyclic_closure(complex_, values, order), defect


def cyclic_obstruction_period(complex_, exponents, order, *, max_states=65536):
    """Find the smallest multiple of a closed cyclic cochain that is a coboundary."""
    values = _cyclic_coefficients(complex_, exponents, order)
    if _cyclic_closure(complex_, values, order) != 0:
        raise ValueError("The exponent cochain must be closed to have a period.")
    if order == 2:
        return 1 if mu2_edge_witness(complex_, values.bool()) is not None else 2
    small = [d for d in range(1, math.isqrt(order) + 1) if order % d == 0]
    divisors = sorted(set(small) | {order // d for d in small})
    for divisor in divisors[:-1]:
        multiple = (values * divisor).remainder(order)
        defect, _ = _cyclic_fit(complex_, multiple, order, max_states)
        if defect is None:
            return None
        if defect == 0:
            return divisor
    return order


def _cyclic_coefficients(complex_, exponents, order):
    if (
        not isinstance(order, int) or order <= 0 or exponents.dtype != torch.long
        or exponents.shape != (len(complex_.faces),) or not exponents.numel()
        or not ((0 <= exponents) & (exponents < order)).all()
    ):
        raise ValueError("Provide one residue in [0, order) for each face of a nonempty comparison.")
    return exponents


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
    edge_correction: torch.Tensor | None = None


@dataclass(frozen=True)
class CoefficientObservations:
    """Face coefficients identified on a prescribed complex and their structural errors."""

    values: torch.Tensor
    inverse: float
    projection: float
    centrality: float


def confidence_bounds(estimate, radius):
    if not math.isfinite(radius) or not math.isfinite(estimate) or min(estimate, radius) < 0:
        raise ValueError("A defect and its confidence radius must be finite and nonnegative.")
    return max(0.0, estimate - radius), estimate + radius


def confidence_family(estimates, radii, failure_budgets):
    """Simultaneous intervals and their union-bound failure budget."""
    estimates, radii, failure_budgets = tuple(estimates), tuple(radii), tuple(failure_budgets)
    if not all(0 <= budget <= 1 for budget in failure_budgets):
        raise ValueError("Failure budgets must be probabilities.")
    intervals = tuple(confidence_bounds(estimate, radius)
                      for estimate, radius, _ in zip(estimates, radii, failure_budgets, strict=True))
    return intervals, math.fsum(failure_budgets)


def frozen_failure_mass(probability, conditional_failure):
    """Average conditional failure probabilities with respect to the frozen complex law."""
    if (probability.ndim != 1 or probability.shape != conditional_failure.shape or not probability.is_floating_point()
            or not torch.all((0 <= probability) & (probability <= 1))
            or not torch.all((0 <= conditional_failure) & (conditional_failure <= 1))):
        raise ValueError("Provide aligned probability masses and conditional failure probabilities.")
    if not torch.isclose(probability.sum(), probability.new_tensor(1)):
        raise ValueError("The probability masses must sum to one.")
    return (probability * conditional_failure).sum()


def margin_decision(bounds, a, b):
    lower, upper = bounds
    if upper <= a:
        return Status.TRIVIAL
    if lower >= b:
        return Status.NONTRIVIAL
    return Status.UNCERTIFIED


def certify_cochain(complex_, observation, thresholds, radius, *, order=None, max_states=65536):
    """Certify identified additive or cyclic face coefficients on a frozen complex."""
    confidence_bounds(0, radius)
    data = {"inverse": observation.inverse, "projection": observation.projection, "centrality": observation.centrality}
    if not complex_.faces:
        return Certificate(reason="no comparison faces", **data)
    if not all(0 <= value <= getattr(thresholds, key) for key, value in data.items()):
        return Certificate(reason="structural diagnostics exceed tolerance", **data)
    if order is None:
        parts = hodge_decomposition(complex_, observation.values)
        closure = (float(torch.linalg.vector_norm(parts.closure)) / math.sqrt(len(complex_.tetrahedra))
                   if complex_.tetrahedra else 0.0)
    else:
        values = _cyclic_coefficients(complex_, observation.values, order)
        closure = _cyclic_closure(complex_, values, order)
    data["closure"] = closure
    if not closure <= thresholds.closure or (order is not None and closure != 0):
        return Certificate(reason="projected cochain fails closure", **data)
    if order is None:
        defect = float(torch.linalg.vector_norm(observation.values - parts.boundary)) / math.sqrt(len(complex_.faces))
        edge = parts.edge
    else:
        defect, edge = _cyclic_fit(complex_, values, order, max_states)
        if defect is None:
            return Certificate(reason="finite coboundary search budget exceeded", **data)
    bounds = confidence_bounds(defect, radius)
    status = margin_decision(bounds, thresholds.trivial, thresholds.nontrivial)
    return Certificate(status, "checked all gates" if status != Status.UNCERTIFIED else "insufficient margin",
                       bounds=bounds, edge_correction=edge if status == Status.TRIVIAL else None, **data)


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
    return certify_cochain(complex_, CoefficientObservations(exponents, inverse, projection, centrality),
                           thresholds, radius, order=order, max_states=max_states)


def certify_positive_scalars(complex_, observed, thresholds, radius, *, projected=None):
    """Use the positive scalar center with additive log coefficients."""
    confidence_bounds(0, radius)
    inverse, projection, triangles = matrix_residuals(complex_, observed, projected)
    data = {"inverse": inverse, "projection": projection}
    if not triangles:
        return Certificate(reason="no comparison faces", **data)
    matrices = torch.stack(tuple(triangles.values()))
    scalar, error = central_scalar_projection(matrices, real=True)
    if not scalar.isfinite().all() or not (scalar > 0).all():
        return Certificate(reason="positive scalar projection is undefined", **data)
    observation = CoefficientObservations(scalar.log(), inverse, projection, _rms(error))
    return certify_cochain(complex_, observation, thresholds, radius)


def repaired_connection(complex_, observed, certificate, tolerance, *, order=None):
    """Apply the proposed edge correction and check strict descent on every face."""
    if tolerance < 0 or not math.isfinite(tolerance):
        raise ValueError("Strict-descent tolerance must be finite and nonnegative.")
    edge = certificate.edge_correction
    if certificate.status != Status.TRIVIAL or edge is None or edge.ndim != 1 or not complex_.faces:
        return None
    if order is None:
        factors = (-edge).exp()
    elif order == 2:
        factors = 1 - 2 * edge.remainder(2)
    else:
        factors = _roots(order, edge)[(-edge).remainder(order)]
    corrected = {(i, j): _oriented(observed, i, j) * scalar
                 for (i, j), scalar in zip(complex_.edges, factors, strict=True)}
    return corrected if strict_descent_residual(complex_, corrected) <= tolerance else None


def strict_descent_residual(complex_, observed):
    """Maximum normalized deviation from the identity on the comparison faces."""
    triangles = tuple(matrix_residuals(complex_, observed)[2].values())
    if not triangles:
        return 0.0
    eye = torch.eye(triangles[0].shape[-1], device=triangles[0].device, dtype=triangles[0].dtype)
    errors = _relative_frobenius(torch.stack(triangles) - eye)
    return float(errors.max()) if errors.isfinite().all() else math.inf


def triangle_error_bound(matrix_bound, edge_error):
    return 3 * matrix_bound ** 2 * edge_error + 3 * matrix_bound * edge_error ** 2 + edge_error ** 3


def triple_perturbation_terms(x, y, z, u, v, w):
    """Expand (x+u)(y+v)(z+w) − xyz in noncommutative multiplication order."""
    return (
        u @ y @ z, x @ v @ z, x @ y @ w,
        u @ v @ z, u @ y @ w, x @ v @ w, u @ v @ w,
    )


def projected_error_bound(lipschitz, matrix_bound, edge_error):
    return lipschitz * triangle_error_bound(matrix_bound, edge_error)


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
