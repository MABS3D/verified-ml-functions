"""Language-modeling metrics, mechanistic probes, and initializer targets."""

import math
from typing import NamedTuple

import torch
from torch.nn import functional as F


def sequence_nll(logits, targets, *, ignore_index=-100):
    """Sum -log p(x_i | x_<i) with logits already aligned to target positions."""
    if targets.ndim < 1 or logits.shape[:-1] != targets.shape:
        raise ValueError("provide a vocabulary vector for each target token")
    terms = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                            reduction="none", ignore_index=ignore_index)
    return terms.reshape_as(targets).sum(dim=-1)


def validation_perplexity(logits, targets, *, ignore_index=-100):
    total = (targets != ignore_index).sum()
    if not total:
        raise ValueError("perplexity needs at least one scored token")
    return (sequence_nll(logits, targets, ignore_index=ignore_index).sum() / total).exp()


def convergence_speed(baseline_pre_pre, baseline_pre, nca_pre_pre, nca_pre):
    if min(baseline_pre_pre, baseline_pre, nca_pre_pre, nca_pre) < 0 or nca_pre_pre + nca_pre == 0:
        raise ValueError("token budgets must be nonnegative and the NCA total must be positive")
    return (baseline_pre_pre + baseline_pre) / (nca_pre_pre + nca_pre)


def pass_at_k(samples, correct, k):
    if not 0 <= correct <= samples or not 1 <= k <= samples:
        raise ValueError("require 0 <= correct <= samples and 1 <= k <= samples")
    all_subsets = math.comb(samples, k)
    return (all_subsets - math.comb(samples - correct, k)) / all_subsets


def normalized_choice_score(accuracy, choices):
    if choices <= 1:
        return accuracy
    chance = 1 / choices
    return max(0, (accuracy - chance) / (1 - chance))


def relative_frequency(tokens, vocabulary):
    if tokens.numel() == 0 or vocabulary < 1 or torch.any((tokens < 0) | (tokens >= vocabulary)):
        raise ValueError("provide nonempty tokens within the vocabulary")
    return tokens.flatten().bincount(minlength=vocabulary) / tokens.numel()


def cosine_warmup(peak, step, warmup, total):
    if not 0 <= warmup < total or step < 0:
        raise ValueError("require 0 <= warmup < total and a nonnegative step")
    if step < warmup:
        return peak * step / warmup
    if step >= total:
        return 0.
    return peak * (1 + math.cos(math.pi * (step - warmup) / (total - warmup))) / 2


class WelchStatistic(NamedTuple):
    t: torch.Tensor
    degrees_of_freedom: torch.Tensor


def welch(candidate, baseline):
    """Welch–Satterthwaite statistic over the last dimension of the runs."""
    candidate = torch.as_tensor(candidate, dtype=torch.float64)
    baseline = torch.as_tensor(baseline, device=candidate.device, dtype=candidate.dtype)
    if min(candidate.ndim, baseline.ndim) < 1:
        raise ValueError("provide a sequence of observations for each group")
    n, m = candidate.shape[-1], baseline.shape[-1]
    if min(n, m) < 2:
        raise ValueError("Welch's test needs at least two observations per group")
    v1 = candidate.var(dim=-1, unbiased=True) / n
    v2 = baseline.var(dim=-1, unbiased=True) / m
    variance = v1 + v2
    if torch.any(variance == 0):
        raise ValueError("at least one group must have nonzero variance")
    return WelchStatistic((candidate.mean(dim=-1) - baseline.mean(dim=-1)) / variance.sqrt(),
                          variance.square() / (v1.square() / (n - 1) + v2.square() / (m - 1)))


def welch_upper_pvalue(statistic):
    """Student-t upper tail, evaluated by SciPy when requested."""
    from scipy.special import stdtr

    df = statistic.degrees_of_freedom.detach().cpu().numpy()
    t = statistic.t.detach().cpu().numpy()
    return torch.as_tensor(stdtr(df, -t), dtype=statistic.t.dtype, device=statistic.t.device)


def expected_attention_distance(pattern, *, average_heads=False):
    """Figure 10's expectation at every query of a [..., heads, T, T] pattern."""
    if pattern.ndim < 2 or pattern.shape[-2] != pattern.shape[-1] or (average_heads and pattern.ndim < 3):
        raise ValueError("expected a square attention pattern with any head dimension before it")
    positions = torch.arange(pattern.shape[-1], device=pattern.device)
    distance = (positions[:, None] - positions[None, :]).clamp_min(0)
    expected = (pattern * distance).sum(dim=-1)
    return expected.mean(dim=-2) if average_heads else expected


def attention_distance_from_qk(q, k, *, average_heads=False):
    scores = q @ k.mT
    causal = torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device).tril()
    probabilities = scores.masked_fill(~causal, -torch.inf).softmax(dim=-1)
    return expected_attention_distance(probabilities, average_heads=average_heads)


def controlled_inputs(prefix, control_suffix):
    if prefix.shape != control_suffix.shape:
        raise ValueError("repeat and control halves must have equal shape")
    return torch.cat((prefix, prefix), dim=-1), torch.cat((prefix, control_suffix), dim=-1)


def prefix_matching_score(repeated, control):
    """Appendix H's paired difference on [samples, ..., 2L, 2L] attention."""
    if repeated.ndim < 3 or repeated.shape != control.shape or repeated.shape[0] == 0:
        raise ValueError("provide matching nonempty batches of attention matrices")
    width = repeated.shape[-1]
    if width < 4 or width % 2 or repeated.shape[-2] != width:
        raise ValueError("the two halves must each have at least two tokens")
    length = width // 2
    query = torch.arange(length, width - 1, device=repeated.device)
    key = query - length + 1
    return (repeated[..., query, key] - control[..., query, key]).mean(dim=(0, -1))


def above_null_heads(null_scores, head_scores):
    if null_scores.numel() == 0:
        raise ValueError("the empirical null must contain at least one score")
    null = null_scores.flatten()
    if null.dtype not in (torch.float32, torch.float64):
        null = null.float()
    return head_scores > torch.quantile(null, .99, interpolation="linear")


def remap_token_ids(tokens):
    """Assign one ID per distinct token, in order of first occurrence."""
    if tokens.ndim != 1:
        raise ValueError("remapping is per sequence")
    values = tokens.tolist()
    alphabet = {token: idx for idx, token in enumerate(dict.fromkeys(values))}
    return torch.tensor([alphabet[token] for token in values], device=tokens.device, dtype=torch.long)


def mimetic_targets(qk_noise, vo_noise, *, alpha_qk, beta_qk, alpha_vo, beta_vo):
    iqk = torch.eye(qk_noise.shape[-1], dtype=qk_noise.dtype, device=qk_noise.device)
    ivo = torch.eye(vo_noise.shape[-1], dtype=vo_noise.dtype, device=vo_noise.device)
    return alpha_qk * qk_noise + beta_qk * iqk, alpha_vo * vo_noise - beta_vo * ivo
