"""Looped transformer equations and mechanistic diagnostics on supplied tensors."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


def attention_scores(x, wq, wk):
    q, k = x @ wq, x @ wk
    return q @ k.mT / math.sqrt(q.shape[-1])


def attention(x, wq, wk, wv, *, causal=True):
    scores = attention_scores(x, wq, wk)
    if causal:
        mask = torch.ones_like(scores, dtype=torch.bool).tril()
        scores = scores.masked_fill(~mask, -torch.inf)
    pattern = scores.softmax(dim=-1)
    return pattern @ (x @ wv), pattern


class TransformerBlock(nn.Module):
    def __init__(self, attend, mlp, *, norms=None):
        super().__init__()
        self.attend = attend
        self.mlp = mlp
        self.norms = nn.ModuleList(norms if norms is not None else (nn.Identity() for _ in range(4)))
        if len(self.norms) != 4:
            raise ValueError("the block has four optional normalizations")

    def forward(self, x):
        n1, n2, n3, n4 = self.norms
        mid = n2(x + self.attend(n1(x)))
        return n4(mid + self.mlp(n3(mid)))


def trace_loops(blocks, x, cycles, *, embedding=None, injection=None):
    """Return post-layer states by cycle and layer, reusing the supplied blocks."""
    blocks = tuple(blocks)
    if cycles < 1 or not blocks or (injection is None) != (embedding is None):
        raise ValueError("provide layers, positive cycles and paired injection/embedding")
    history = []
    for _ in range(cycles):
        if injection is not None:
            x = injection(torch.cat((embedding, x), dim=-1))
        states = []
        for layer in blocks:
            x = layer(x)
            states.append(x)
        history.append(torch.stack(states))
    return torch.stack(history)


def phase_cosine(trace):
    """One cosine per token against that layer's final-cycle representation."""
    return F.cosine_similarity(trace, trace[-1:], dim=-1)


def entropy(probs):
    return -torch.special.xlogy(probs, probs).sum(dim=-1)


def mixing_score(pattern):
    n = pattern.shape[-1]
    if n < 2 or pattern.shape[-2] != n:
        raise ValueError("mixing needs a square causal pattern with two or more tokens")
    allowed = torch.arange(2, n + 1, device=pattern.device, dtype=pattern.dtype)
    return (entropy(pattern.tril())[..., 1:] / allowed.log()).mean(dim=-1)


def mean_row_entropy(pattern):
    return entropy(pattern).mean(dim=-1)


def sink_score(pattern, key=0):
    return pattern[..., key].mean(dim=-1)


def sink_rate(pattern, key=0, threshold=.3):
    return (sink_score(pattern, key) >= threshold).to(pattern.dtype).mean(dim=-1)


def column_concentration(pattern):
    n = pattern.shape[-1]
    if n < 2 or pattern.shape[-2] != n:
        raise ValueError("column concentration needs a square pattern of size at least two")
    return 1 - entropy(pattern.mean(dim=-2)) / math.log(n)


def attention_scores_bound(x, y, wq, wk):
    """Equation (11) in the Frobenius norm."""
    k = wq @ wk.mT
    norm = torch.linalg.matrix_norm
    b = torch.maximum(norm(x), norm(y))
    return 2 * b * norm(k) * norm(x - y) / math.sqrt(wq.shape[-1])


def attention_bound(x, y, wq, wk, *, lipschitz=.5):
    """Equation (12) in the Frobenius norm, given L_sm."""
    return lipschitz * attention_scores_bound(x, y, wq, wk)


def update_state(x, embedding, a, b, residual):
    """Eq. (4) with states stored as row vectors."""
    return x @ a.mT + embedding @ b.mT + residual(x, embedding)


def spectral_radius(matrix):
    return torch.linalg.eigvals(matrix).abs().amax(dim=-1)


def logit_lens(states, final_norm, unembed):
    return unembed(final_norm(states))


def linear_probe(states, weight, bias, *, eps=1e-5):
    """Score each option from the token mean, with non-affine LayerNorm."""
    pooled = states.mean(dim=-2)
    normalized = F.layer_norm(pooled, (pooled.shape[-1],), eps=eps)
    return normalized @ weight + bias


def option_log_score(logits, targets):
    """Sum next-token log probabilities over the option's tokens."""
    token_log_probs = logits.log_softmax(dim=-1).gather(dim=-1, index=targets.unsqueeze(-1))
    return token_log_probs.squeeze(-1).sum(dim=-1)


def option_accuracy(scores, answers):
    return (scores.argmax(dim=-1) == answers).to(scores.dtype).mean()


class Behavior(NamedTuple):
    label: torch.Tensor
    frequency: torch.Tensor
    amplitude: torch.Tensor
    slope: torch.Tensor


def limiting_behavior(series, *, threshold=.05, fixed_fraction=.9, norm_series=False):
    """Algorithm 1 on the final window, with the reference firing already excluded.

    Labels 0, 1, 2 and 3 denote fixed point, orbit, slider and unknown.
    """
    n = series.shape[-1]
    if n < 2 or threshold <= 0 or not 0 <= fixed_fraction <= 1:
        raise ValueError("invalid series length or classification thresholds")
    if series.dtype not in (torch.float32, torch.float64):
        series = series.float()
    t = torch.arange(n, device=series.device, dtype=series.dtype)
    t = t - t.mean()
    centered = series - series.mean(dim=-1, keepdim=True)
    slope = (centered * t).sum(dim=-1) / t.square().sum()
    residual = centered - slope[..., None] * t
    hann = torch.hann_window(n, periodic=False, device=series.device, dtype=series.dtype)
    power = torch.fft.rfft(residual * hann).abs()[..., 1:]
    peak, index = power.max(dim=-1)
    amplitude = 4 * peak / n
    close = series <= threshold if norm_series else series >= 1 - threshold
    fixed = close.sum(dim=-1) >= fixed_fraction * n
    orbit = (amplitude >= threshold / 2) & (index + 1 >= 2)
    drift = -slope if norm_series else slope
    label = torch.where(fixed, 0, torch.where(orbit, 1, torch.where(drift > threshold / n, 2, 3)))
    return Behavior(label, (index + 1) / n, amplitude, drift)
