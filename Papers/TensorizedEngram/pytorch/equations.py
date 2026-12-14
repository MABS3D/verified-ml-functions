"""CP factor sharing, order absorption, gated memory and causal convolution. See the companion guide for conventions."""

import torch
import math
from torch import nn
from torch.nn import functional as F


def mode_product(tensor, matrix, axis):
    return torch.tensordot(matrix, tensor, dims=([1], [axis])).movedim(0, axis)


def cp_entry(factors, indices):
    if len(factors) != len(indices) or not factors:
        raise ValueError("one index per mode")
    return torch.stack([f[i] for f, i in zip(factors, indices)]).prod(0).sum(-1)


def suffix_coefficients(factor, absorbed):
    if torch.linalg.matrix_rank(factor) < factor.size(1):
        raise ValueError("expected full column rank")
    return torch.linalg.pinv(factor.T) @ absorbed


def bpb(cross_entropy, tokens, byte_count):
    return cross_entropy * tokens / (math.log(2) * byte_count)


def _rms(x, eps):
    return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()


def engram(heads, hidden, key_weight, value_weight, eps=1e-6):
    x = torch.cat(heads, dim=-1)
    k, v = x @ key_weight, x @ value_weight
    score = (_rms(hidden, eps) * _rms(k, eps)).sum(-1, keepdim=True)
    return (score / math.sqrt(k.size(-1))).sigmoid() * v


class TNGram(nn.Module):
    """Inputs [batch, time] and [batch, time, hidden]. Each row is a document."""

    def __init__(self, vocab, hidden, order, rank, pad=0, eps=1e-6):
        super().__init__()
        if order < 2 or rank < 1 or not 0 <= pad < vocab:
            raise ValueError("invalid maximum order, pad or rank")
        self.order, self.pad, self.eps = order, pad, eps
        self.factors = nn.Parameter(torch.randn(order, vocab, rank))
        self.absorbed = nn.Parameter(torch.ones(order - 2, rank))
        self.log_scales = nn.Parameter(torch.zeros(order - 1))
        self.kv = nn.Linear((order - 1) * rank, 2 * hidden, bias=False)
        self.conv = nn.Conv1d(hidden, hidden, 3, groups=hidden, dilation=order, bias=False)

    def latents(self, ids):
        windows = F.pad(ids, (self.order - 1, 0), value=self.pad).unfold(-1, self.order, 1)
        slots = torch.arange(self.order, device=ids.device)
        rows = self.factors[slots, windows]
        suffix = rows.flip(-2).cumprod(-2).flip(-2)[..., :-1, :]
        first = self.factors.new_ones((1, self.factors.size(-1)))
        prefix = torch.cat((first, self.absorbed)).cumprod(0)
        return (suffix * prefix).flip(-2)  # 2, ..., N

    def forward(self, ids, h):
        if ids.ndim != 2 or h.shape[:-1] != ids.shape:
            raise ValueError("expected one hidden vector per token")
        e = _rms(self.latents(ids), self.eps) * self.log_scales.exp()[:, None]
        k, v = self.kv(e.flatten(-2)).chunk(2, -1)
        score = (_rms(h, self.eps) * _rms(k, self.eps)).sum(-1, keepdim=True)
        a = score / math.sqrt(k.size(-1))
        gate = (a.sign() * a.abs().clamp_min(self.eps).sqrt()).sigmoid()
        value = gate * v
        seq = F.pad(_rms(value, self.eps).transpose(1, 2), (2 * self.order, 0))
        return value + F.silu(self.conv(seq).transpose(1, 2))


def absorb(factor, token_weights):
    """Contract a [vocab, rank] mode with [vocab] weights before using Eq. 9."""
    if factor.ndim != 2 or token_weights.shape != factor.shape[:1]:
        raise ValueError("one coefficient per vocabulary row")
    return token_weights @ factor


def fused_projection(factor, order_maps):
    """Shared F[d,r] and W[orders,d,out] produce M[orders,r,out]."""
    return factor.T @ order_maps
