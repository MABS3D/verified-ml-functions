"""The two TwistedMerge algorithms with explicit data roles and branch evidence."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math

import torch

from .merging import invariant_readout, rank_admissible
from .twisted import (
    Certificate, CoefficientObservations, ComparisonComplex, Status, Thresholds, certify_cochain,
    certify_cyclic, certify_positive_scalars, repaired_connection, strict_descent_residual, synchronize_tree,
)


@dataclass(frozen=True)
class DataRoles:
    construction: object
    alignment: object
    certification: object
    selection: object
    test: object = None


@dataclass(frozen=True)
class Cost:
    parameters: float = 1.0
    memory: float = 1.0
    inference: float = 1.0
    branches: int = 1


@dataclass(frozen=True)
class Candidate:
    name: str
    predictor: object
    cost: Cost = Cost()


@dataclass(frozen=True)
class Alignment:
    transitions: Mapping
    pairwise_loss: float


@dataclass(frozen=True)
class RankGate:
    index: int | None = None
    lower_bound: int | None = None

    def __post_init__(self):
        if (self.index is None) == (self.lower_bound is None):
            raise ValueError("Provide exactly one kind of certified rank constraint.")
        value = self.index if self.index is not None else self.lower_bound
        if not isinstance(value, int) or value < 1:
            raise ValueError("Rank constraints must be positive integers.")

    def accepts(self, rank):
        return rank_admissible(rank, index=self.index, lower_bound=self.lower_bound)


@dataclass(frozen=True)
class Readout:
    pool: torch.Tensor
    generators: tuple[torch.Tensor, ...]
    tolerance: float

    def checked(self):
        if (self.pool.ndim != 2 or not self.pool.numel() or not self.pool.isfinite().all()
                or not 0 <= self.tolerance < math.inf or not self.generators):
            return False
        width = self.pool.shape[1]
        if any(operator.shape != (width, width) or not operator.isfinite().all()
               or torch.linalg.matrix_rank(operator) != width for operator in self.generators):
            return False
        return invariant_readout(self.pool, self.generators, self.tolerance)

    def has_noncommuting_pair(self):
        for i, first in enumerate(self.generators):
            for second in self.generators[i + 1:]:
                if float(torch.linalg.matrix_norm(first @ second - second @ first, ord="fro")) > self.tolerance:
                    return True
        return False


@dataclass(frozen=True)
class ProjectiveTrial:
    candidate: Candidate
    maximum_overlap_residual: float
    readout: Readout


@dataclass(frozen=True)
class HolonomyTrial:
    candidate: Candidate
    readout: Readout
    maximum_relation_residual: float


@dataclass(frozen=True)
class CoefficientSystem:
    name: str
    thresholds: Thresholds
    radius: float
    order: int | None = None
    observe: Callable[..., CoefficientObservations] | None = None
    rank_gate: RankGate | None = None
    ranks: tuple[int, ...] = ()
    construct_lift: Callable[..., ProjectiveTrial | None] | None = None
    max_states: int | None = 65536


@dataclass(frozen=True)
class GaugeFamily:
    name: str
    fit: Callable[..., Alignment]
    pairwise_limit: float
    strict_limit: float
    coefficients: tuple[CoefficientSystem, ...] = ()
    project: Callable[..., Mapping] | None = None
    build_strict: Callable[..., Candidate | None] | None = None
    synchronize: Callable[..., Mapping] | None = None
    trusted_edges: tuple[tuple[int, int], ...] | None = None
    build_branch: Callable[..., HolonomyTrial | None] | None = None

    def __post_init__(self):
        if not 0 <= self.pairwise_limit < math.inf or not 0 <= self.strict_limit < math.inf:
            raise ValueError("Gauge tolerances must be finite and nonnegative.")


@dataclass(frozen=True)
class Diagnostic:
    family: str
    stage: str
    detail: str
    coefficient: str | None = None
    rank: int | None = None
    certificate: Certificate | None = None
    pairwise_loss: float | None = None


@dataclass(frozen=True)
class ScoredCandidate:
    candidate: Candidate
    kind: str
    loss: float


@dataclass(frozen=True)
class MergeResult:
    complex: ComparisonComplex
    selected: Candidate | None
    validation: tuple[ScoredCandidate, ...]
    diagnostics: tuple[Diagnostic, ...]
    holdout: object = None


def _certify(complex_, observed, projected, spec, certification_data):
    if spec.observe is not None:
        observation = spec.observe(complex_, observed, projected, certification_data)
        return certify_cochain(complex_, observation, spec.thresholds, spec.radius, order=spec.order,
                               max_states=spec.max_states)
    if spec.order is None:
        return certify_positive_scalars(complex_, observed, spec.thresholds, spec.radius, projected=projected)
    return certify_cyclic(complex_, observed, spec.thresholds, spec.radius, order=spec.order,
                          projected=projected, max_states=spec.max_states)


def _projective_trials(checkpoints, complex_, fitted, evidence, family, spec, certification_data):
    if spec.rank_gate is None or spec.construct_lift is None:
        yield None, Diagnostic(family.name, "rank", "no certified rank construction", spec.name)
        return
    for rank in sorted(set(spec.ranks)):
        if not spec.rank_gate.accepts(rank):
            yield None, Diagnostic(family.name, "rank", "rank gate rejected the candidate", spec.name, rank)
            continue
        try:
            trial = spec.construct_lift(checkpoints, complex_, fitted, evidence, rank, certification_data)
            passed = (trial is not None and 0 <= trial.maximum_overlap_residual <= family.strict_limit
                      and trial.readout.checked())
        except torch.linalg.LinAlgError:
            trial, passed = None, False
        detail = "verified overlaps and readout" if passed else "construction, overlap or readout check failed"
        yield trial.candidate if passed else None, Diagnostic(family.name, "projective", detail, spec.name, rank)


def _gauge_candidates(checkpoints, complex_, roles, family, *, allow_lifts):
    try:
        alignment = family.fit(checkpoints, complex_, roles.alignment)
    except torch.linalg.LinAlgError:
        yield None, "", Diagnostic(family.name, "alignment", "edge fit failed")
        return
    observed = alignment.transitions
    passed = 0 <= alignment.pairwise_loss <= family.pairwise_limit
    yield None, "", Diagnostic(family.name, "pairwise", "passed" if passed else "pairwise gate failed",
                                pairwise_loss=alignment.pairwise_loss)
    if passed and family.build_strict is not None and complex_.edges:
        try:
            if family.synchronize is None:
                flat = synchronize_tree(complex_, observed, root=complex_.vertices[0],
                                        trusted_edges=family.trusted_edges)
            else:
                flat = family.synchronize(complex_, observed, roles.alignment)
            verified = strict_descent_residual(complex_, flat) <= family.strict_limit
        except (ValueError, torch.linalg.LinAlgError):
            verified = False
        strict = family.build_strict(checkpoints, complex_, flat) if verified else None
        yield strict, "synchronized", Diagnostic(family.name, "synchronization",
                                                "candidate built" if strict else "synchronization unavailable")
    try:
        projected = (family.project(complex_, observed, roles.certification)
                     if family.project is not None else None)
    except torch.linalg.LinAlgError:
        yield None, "", Diagnostic(family.name, "projection", "structured projection failed")
        return
    fitted = observed if projected is None else projected
    for spec in family.coefficients:
        try:
            evidence = _certify(complex_, observed, projected, spec, roles.certification)
        except torch.linalg.LinAlgError:
            evidence = Certificate(reason="transition or projection was singular")
        yield None, "", Diagnostic(family.name, "central", evidence.reason, spec.name, certificate=evidence)
        if evidence.status == Status.TRIVIAL and family.build_strict is not None:
            try:
                fixed = repaired_connection(complex_, fitted, evidence, family.strict_limit, order=spec.order)
                candidate = None if fixed is None else family.build_strict(checkpoints, complex_, fixed)
            except torch.linalg.LinAlgError:
                candidate = None
            yield candidate, "corrected", Diagnostic(family.name, "correction",
                                                      "strict overlaps verified" if candidate else "strict overlap check failed",
                                                      spec.name)
        if allow_lifts and evidence.status == Status.NONTRIVIAL:
            for candidate, record in _projective_trials(checkpoints, complex_, fitted, evidence, family, spec,
                                                        roles.certification):
                yield candidate, "projective", record
    if allow_lifts and family.build_branch is not None:
        try:
            trial = family.build_branch(checkpoints, complex_, fitted, roles.certification)
            passed = (trial is not None and 0 <= trial.maximum_relation_residual <= family.strict_limit
                      and trial.readout.checked() and trial.readout.has_noncommuting_pair())
        except torch.linalg.LinAlgError:
            trial, passed = None, False
        detail = "verified holonomy relations and readout" if passed else "holonomy relation or readout check failed"
        yield trial.candidate if passed else None, "branch", Diagnostic(family.name, "nonabelian", detail)


def twisted_merge(checkpoints, data, *, freeze_complex, ordinary, families, validation_loss,
                  evaluate_test=None, allow_lifts=True):
    """Freeze K, fit and certify candidates, select once, then evaluate the frozen choice."""
    complex_ = freeze_complex(data.construction)
    if not isinstance(complex_, ComparisonComplex):
        raise ValueError("Complex construction must return a frozen ComparisonComplex.")
    candidates = [(candidate, "ordinary") for candidate in ordinary(checkpoints, data.selection)]
    diagnostics = []
    for family in families:
        for candidate, kind, diagnostic in _gauge_candidates(checkpoints, complex_, data, family,
                                                             allow_lifts=allow_lifts):
            diagnostics.append(diagnostic)
            if candidate is not None:
                candidates.append((candidate, kind))
    scored = tuple(ScoredCandidate(candidate, kind, float(validation_loss(candidate.predictor, data.selection)))
                   for candidate, kind in candidates)
    if any(not math.isfinite(item.loss) for item in scored):
        raise ValueError("Admitted predictors require finite validation losses.")
    selected = min(scored, key=lambda item: item.loss).candidate if scored else None
    holdout = (evaluate_test or validation_loss)(selected.predictor, data.test) if (
        selected is not None and data.test is not None
    ) else None
    return MergeResult(complex_, selected, scored, tuple(diagnostics), holdout)
