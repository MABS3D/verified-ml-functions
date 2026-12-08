"""Headroom-weighted residual refinement over a caller-supplied merge operator."""

import math
from dataclasses import dataclass

import torch


FINE_STRENGTHS = tuple(i / 20 for i in range(21))
COARSE_STRENGTHS = tuple(i / 10 for i in range(11))
TEMPERATURES = tuple(i / 10 for i in range(1, 31))
VISION_LORA_STRENGTHS = (0., .1, .2, .3, .4, .6, 1.)
LANGUAGE_LORA_STRENGTHS = (0., .01, .02, .03, .05, .08, .1, .15, .2, .3, .4, .5)
VALIDATION_MARGIN = .0005


def task_vectors(backbone, experts):
    return experts - backbone


def lora_update(b, a, scale=1.):
    return scale * (b @ a)


def isotropize_direction(matrix):
    """Flatten the reduced singular spectrum of a matrix direction."""
    if matrix.ndim < 2 or min(matrix.shape[-2:]) < 1:
        raise ValueError("isotropization needs a nonempty matrix")
    work = matrix.float() if matrix.dtype in (torch.float16, torch.bfloat16) else matrix
    u, singular, vh = torch.linalg.svd(work, full_matrices=False)
    return (u @ vh * singular.mean(dim=-1)[..., None, None]).to(matrix)


def _accuracy_vector(values, reference, *, positive=False):
    result = torch.as_tensor(values, dtype=torch.float64, device=reference.device)
    if result.shape != reference.shape or not torch.isfinite(result).all():
        raise ValueError("provide one finite accuracy per task")
    if (result < 0).any() or (positive and (result == 0).any()):
        raise ValueError("accuracies must be nonnegative and expert accuracies must be positive")
    return result


def headroom(expert, base):
    expert = torch.as_tensor(expert, dtype=torch.float64)
    if expert.ndim != 1 or expert.numel() == 0:
        raise ValueError("expected a nonempty vector of expert accuracies")
    expert = _accuracy_vector(expert, expert, positive=True)
    base = _accuracy_vector(base, expert)
    return (1 - base / expert).clamp_min(0)


def headroom_weights(gaps, temperature_constant):
    gaps = torch.as_tensor(gaps, dtype=torch.float64)
    if gaps.ndim != 1 or gaps.numel() == 0 or not torch.isfinite(gaps).all():
        raise ValueError("expected a nonempty finite vector of headrooms")
    if not math.isfinite(temperature_constant) or temperature_constant <= 0:
        raise ValueError("the temperature constant must be finite and positive")
    temperature = temperature_constant * gaps.std(unbiased=False)
    if gaps.max() == gaps.min() or temperature == 0:
        return torch.ones_like(gaps)
    return gaps.numel() * ((gaps - gaps.max()) / temperature).softmax(dim=0)


def normalized_accuracy(expert, actual):
    expert = torch.as_tensor(expert, dtype=torch.float64)
    if expert.ndim != 1 or expert.numel() == 0:
        raise ValueError("expected a nonempty vector of expert accuracies")
    expert = _accuracy_vector(expert, expert, positive=True)
    actual = _accuracy_vector(actual, expert)
    return (actual / expert).mean()


def fixed_merge(vectors, coefficients):
    weights = torch.as_tensor(coefficients, dtype=vectors.dtype, device=vectors.device)
    if weights.shape != (vectors.shape[0],):
        raise ValueError("provide one fixed coefficient per task vector")
    return _weighted(vectors, weights).sum(dim=0)


def task_arithmetic(vectors):
    return vectors.sum(dim=0)


def _weighted(vectors, weights):
    return vectors * weights.to(vectors).reshape((-1,) + (1,) * (vectors.ndim - 1))


def _merge(op, vectors, backbone):
    merged = op(vectors)
    if merged.shape != backbone.shape or merged.device != backbone.device or merged.dtype != backbone.dtype:
        raise ValueError("the merger must return a tensor in the backbone's shape, device and dtype")
    return merged


def _strengths_with_zero_first(strengths):
    seen = {0.}
    for strength in strengths:
        strength = float(strength)
        if not math.isfinite(strength):
            raise ValueError("all candidate strengths must be finite")
        if strength not in seen:
            yield strength
            seen.add(strength)


def _scan(base_score, evaluate, strengths, *, patience=None, early_minimum=0.):
    best_strength, best_score = 0., base_score
    evaluated = [(0., base_score)]
    misses = 0
    for strength in _strengths_with_zero_first(strengths):
        score = float(evaluate(strength))
        if not math.isfinite(score):
            raise ValueError("the validation criterion must be finite")
        evaluated.append((strength, score))
        if score > best_score:
            best_strength, best_score = strength, score
            misses = 0
        elif patience is not None and strength >= early_minimum:
            misses += 1
            if misses >= patience:
                break
        else:
            misses = 0
    return best_strength, best_score, tuple(evaluated)


@dataclass(frozen=True)
class MergeResult:
    model: torch.Tensor
    base: torch.Tensor
    direction: torch.Tensor
    gaps: torch.Tensor
    weights: torch.Tensor
    strength: float
    validation_score: float
    base_score: float
    evaluations: tuple


@torch.no_grad()
def hr_merge(backbone, deltas, merge, *, base_scale, validate, expert_validation,
             strengths=FINE_STRENGTHS, temperature_constant=1.4, margin=0.,
             refinement_merge=None, base_validation=None, construction_validate=None,
             refinement_transform=None, patience=None, early_minimum=0.):
    """Run Algorithm 1 with a base scale selected by the base method.

    The first axis of deltas indexes tasks. validate(model) returns one accuracy
    per task on the selection split. construction_validate can supply the base
    accuracies on an independent split for headroom. The expert normalizers stay
    fixed throughout selection.
    """
    if deltas.ndim != backbone.ndim + 1 or deltas.shape[1:] != backbone.shape or deltas.shape[0] == 0:
        raise ValueError("provide a nonempty stack of task vectors in the backbone space")
    if deltas.dtype != backbone.dtype or deltas.device != backbone.device or not backbone.is_floating_point():
        raise ValueError("the backbone and vectors must share floating dtype and device")
    if not math.isfinite(base_scale) or not math.isfinite(margin) or margin < 0:
        raise ValueError("provide a finite base scale and a finite nonnegative validation margin")
    if patience is not None and patience < 1:
        raise ValueError("patience must be positive")

    expected_shape = torch.empty(deltas.shape[0], device=backbone.device)
    expert = _accuracy_vector(expert_validation, expected_shape, positive=True)
    base_update = base_scale * _merge(merge, deltas, backbone)
    base = backbone + base_update
    base_acc = _accuracy_vector(validate(base) if base_validation is None else base_validation, expert)
    construction_acc = base_acc if construction_validate is None else _accuracy_vector(
        construction_validate(base), expert)
    gaps = headroom(expert, construction_acc)
    weights = headroom_weights(gaps, temperature_constant)
    residuals = _weighted(deltas - base_update, weights)
    operator = merge if refinement_merge is None else refinement_merge
    direction = _merge(operator, residuals, backbone)
    if refinement_transform is not None:
        direction = _merge(refinement_transform, direction, backbone)
    base_score = float((base_acc / expert).mean())
    if not math.isfinite(base_score):
        raise ValueError("the normalized base criterion must be finite")

    def evaluate(strength):
        return (_accuracy_vector(validate(base + strength * direction), expert) / expert).mean()

    strength, score, evaluated = _scan(base_score, evaluate, strengths, patience=patience,
                                       early_minimum=early_minimum)
    if score <= base_score + margin:
        return MergeResult(base, base, direction, gaps, weights, 0., base_score, base_score, evaluated)
    return MergeResult(base + strength * direction, base, direction, gaps, weights, strength,
                       score, base_score, evaluated)


def calibrate_temperature(cells, temperatures=TEMPERATURES, strengths=COARSE_STRENGTHS,
                          margin=VALIDATION_MARGIN):
    """Return the best c on the first calibration cell that clears the margin.

    Each cell is (baseline_score, score_at_c_and_strength). Scores are ratios.
    """
    temperatures, strengths = tuple(temperatures), tuple(strengths)
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("the calibration margin must be finite and nonnegative")
    for baseline, evaluate in cells:
        best, best_score = None, float(baseline) + margin
        for temperature in temperatures:
            _, score, _ = _scan(float(baseline), lambda a: evaluate(temperature, a), strengths)
            if score > best_score:
                best, best_score = temperature, score
        if best is not None:
            return best
    return None


def top_residual_mask(residual, percent):
    if not math.isfinite(percent) or not 0 <= percent <= 100:
        raise ValueError("percentage must lie between 0 and 100")
    flat = residual.reshape(-1)
    count = math.floor(flat.numel() * percent / 100)
    best = flat.abs().argsort(descending=True, stable=True)[:count]
    keep = torch.zeros_like(flat, dtype=torch.bool)
    keep[best] = True
    return keep.reshape(residual.shape)


def patched_model(base, residual, percent):
    return base + torch.where(top_residual_mask(residual, percent), residual, 0)


def fixed_round_two_direction(residuals, weights, coefficients, first_strength):
    """Equation (28) for a fixed-coefficient merge and fixed weights."""
    weights = torch.as_tensor(weights, dtype=residuals.dtype, device=residuals.device)
    coefficients = torch.as_tensor(coefficients, dtype=residuals.dtype, device=residuals.device)
    combined = weights * coefficients
    first = fixed_merge(residuals, combined)
    return (1 - first_strength * combined.sum()) * first


def effective_strength(first, second, coefficient_mass):
    return first + second * (1 - first * coefficient_mass)
