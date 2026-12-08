"""Numerical fusion, routing and response evaluation for EvidentialRAG."""

from collections import Counter
from dataclasses import dataclass
from enum import IntEnum
import re
import unicodedata

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Mass:
    singleton: torch.Tensor
    ignorance: torch.Tensor


@dataclass(frozen=True)
class Fusion:
    mass: Mass
    pairwise_conflict: torch.Tensor
    route: torch.Tensor


class Route(IntEnum):
    DIRECT = 0
    CONFLICT_AWARE = 1
    ABSTAIN = 2


def concentrations(evidence):
    if evidence.ndim < 1 or not evidence.shape[-1] or not (evidence.isfinite() & (evidence >= 0)).all():
        raise ValueError("Provide finite nonnegative evidence on a nonempty frame.")
    if evidence.dtype in (torch.float16, torch.bfloat16):
        evidence = evidence.float()
    alpha = evidence + 1
    return alpha, alpha.sum(dim=-1, keepdim=True)


def evidence_mass(evidence):
    alpha, strength = concentrations(evidence)
    return Mass(evidence.to(alpha) / strength, evidence.shape[-1] / strength.squeeze(-1)), alpha / strength


def conflict(left, right):
    shared = (left.singleton * right.singleton).sum(dim=-1)
    return (left.singleton.sum(dim=-1) * right.singleton.sum(dim=-1) - shared).clamp_min(0)


def fuse_pair(left, right, transfer):
    """Apply the pairwise rule, preserving the printed zero-support branch."""
    if not 0 <= transfer <= 1 or left.singleton.shape != right.singleton.shape:
        raise ValueError("Match frames and supply a transfer in [0,1].")
    ignorance = left.ignorance * right.ignorance + transfer * conflict(left, right)
    support = (left.singleton * right.singleton + left.singleton * right.ignorance.unsqueeze(-1)
               + left.ignorance.unsqueeze(-1) * right.singleton)
    total = support.sum(dim=-1, keepdim=True)
    scale = (1 - ignorance).unsqueeze(-1) / torch.where(total > 0, total, 1)
    return Mass(support * scale, ignorance)


def route(uncertainty, low=0.35, high=0.65):
    if not 0 <= low < high <= 1:
        raise ValueError("Use increasing routing thresholds in [0,1].")
    return (uncertainty >= low).long() + (uncertainty >= high).long()


def evidential_route(evidence, *, transfer=0.6, low=0.35, high=0.65):
    """Fuse the sources in reranker order and route using the final frame mass."""
    if evidence.ndim < 2 or not evidence.shape[-2]:
        raise ValueError("Supply at least one source on an aligned claim frame.")
    masses, _ = evidence_mass(evidence)
    original = tuple(Mass(b, u) for b, u in zip(masses.singleton.unbind(-2), masses.ignorance.unbind(-1)))
    fused = original[0]
    for following in original[1:]:
        fused = fuse_pair(fused, following, transfer)
    diagnostics = [conflict(m, n) for i, m in enumerate(original) for n in original[i + 1:]]
    average = torch.stack(diagnostics).mean(dim=0) if diagnostics else torch.zeros_like(fused.ignorance)
    return Fusion(fused, average, route(fused.ignorance, low, high))


def _normalized(text):
    basic = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.sub(r"[^\w\s]", " ", basic).split())


def align_claim_evidence(sources, *, canonicalize=_normalized, dtype=torch.float64, device=None):
    """Build the frame from canonical claim IDs and sum evidence within each source."""
    rows = tuple(tuple((canonicalize(claim), value) for claim, value in source) for source in sources)
    if not rows:
        raise ValueError("Provide at least one evaluated source.")
    claims = tuple(dict.fromkeys(key for row in rows for key, _ in row if key))
    if not claims:
        return claims, torch.zeros((len(rows), 1), dtype=dtype, device=device)
    index = {claim: i for i, claim in enumerate(claims)}
    evidence = torch.zeros((len(rows), len(claims)), dtype=dtype, device=device)
    for source, row in enumerate(rows):
        for key, value in row:
            if key:
                evidence[source, index[key]] += value
    return claims, evidence


def exact_match(prediction, reference, *, normalize=_normalized):
    return float(normalize(prediction) == normalize(reference))


def _f_measure(precision, recall, beta=1):
    denominator = recall + beta**2 * precision
    return (1 + beta**2) * recall * precision / denominator if denominator else 0.0


def token_f1(prediction, reference, *, normalize=_normalized, multiset=True):
    a, b = normalize(prediction).split(), normalize(reference).split()
    if not multiset:
        a, b = set(a), set(b)
    overlap = sum((Counter(a) & Counter(b)).values())
    return _f_measure(overlap / len(a), overlap / len(b)) if a and b else 0.0


def rouge_l(prediction, reference, *, beta=1.0, normalize=_normalized):
    a, b = normalize(prediction).split(), normalize(reference).split()
    if not a or not b:
        return 0.0
    previous = [0] * (len(b) + 1)
    for token in a:
        current = [0]
        for j, other in enumerate(b):
            current.append(previous[j] + 1 if token == other else max(previous[j + 1], current[-1]))
        previous = current
    return _f_measure(previous[-1] / len(a), previous[-1] / len(b), beta)


def bert_score(prediction, reference):
    if prediction.ndim != 2 or reference.ndim != 2 or not prediction.numel() or not reference.numel():
        raise ValueError("BERTScore requires nonempty contextual embedding sequences.")
    similarity = F.normalize(prediction, dim=-1) @ F.normalize(reference, dim=-1).T
    p, r = similarity.amax(dim=1).mean(), similarity.amax(dim=0).mean()
    denominator = p + r
    return p, r, torch.where(denominator != 0, 2 * p * r / denominator, 0)


def annotated_rates(hallucinated, conflicting, resolved):
    if hallucinated.ndim != 1 or hallucinated.shape != conflicting.shape or resolved.shape != conflicting.shape:
        raise ValueError("Supply aligned binary annotations.")
    return hallucinated.double().mean(), resolved[conflicting].double().mean() if conflicting.any() else None


def refusal_metrics(refused, warranted):
    common = float((refused & warranted).sum())
    selected, target = int(refused.sum()), int(warranted.sum())
    precision = common / selected if selected else 0.0
    recall = common / target if target else 0.0
    return precision, recall, _f_measure(precision, recall)


def calibration_error(mass, correct, *, bins=15):
    c = mass.singleton.amax(dim=-1)
    if c.ndim != 1 or c.shape != correct.shape or not c.numel() or bins < 1:
        raise ValueError("Provide one confidence and label per item.")
    group = (c * bins).long().clamp(max=bins - 1)
    return c.new_zeros(bins).scatter_add_(0, group, c - correct.to(c)).abs().sum() / c.numel()


def relative_cost(latency, naive_latency):
    if naive_latency <= 0:
        raise ValueError("The reference latency must be positive.")
    return latency / naive_latency


def cohen_kappa(first, second, *, categories=2):
    if first.shape != second.shape or first.ndim != 1 or not first.numel() or categories < 2:
        raise ValueError("Provide aligned nominal ratings.")
    p, q = (x.bincount(minlength=categories).double() / x.numel() for x in (first, second))
    chance = p @ q
    return ((first == second).double().mean() - chance) / (1 - chance) if chance != 1 else None
