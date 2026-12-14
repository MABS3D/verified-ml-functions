"""Stream-equivariant embeddings, aggregation and open-vocabulary prediction. See the companion guide for conventions."""

import torch
import math
from torch import nn


def variants(vocab, k):
    return math.perm(vocab, k)


def consistency(predictions, inverse):
    """Undo each permutation before counting distinct predicted sequences."""
    if len(predictions) < 2:
        raise ValueError("score needs at least two variants")
    canonical = inverse.gather(1, predictions)
    return 1 - (canonical.unique(dim=0).size(0) - 1) / (len(predictions) - 1)


def embed(tokens, weight, k):
    base = weight.size(0) - 2
    if k < 0 or tokens.ndim != 1 or ((tokens < 0) | (tokens >= base + k)).any():
        raise ValueError("symbols must be densely indexed after base tokens")
    owner = tokens == base + torch.arange(max(k, 1), device=tokens.device)[:, None]
    ids = torch.where(tokens < base, tokens, base + (~owner).long())
    return weight[ids], owner


def aggregate(h, owner):
    if owner.shape != h.shape[:2] or (owner.sum(0) > 1).any():
        raise ValueError("at most one stream owns each position")
    return torch.where(owner.any(0)[:, None], (h * owner[..., None]).sum(0), h.mean(0))


def project(h, weight, k):
    if h.size(0) != max(1, k):
        raise ValueError("unexpected stream count")
    z = h @ weight.T
    return torch.cat((z[..., :-2].mean(0), z[:k, :, -2].T), -1)


class StreamLayer(nn.Module):
    """One encoder or decoder layer. Stream dimension doubles as MHA batch."""

    def __init__(self, d, heads, modes=(), dropout=0.0):
        super().__init__()
        self.modes = tuple(modes)
        if set(self.modes) - {"per", "agg"}:
            raise ValueError("invalid cross-attention mode")
        n = len(self.modes) + 2
        self.attn = nn.ModuleList(
            nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(n)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(n + 1))
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, h, owner, causal=False, encoder=None, padding=None):
        mask = None
        if causal:
            mask = torch.ones(h.size(1), h.size(1), device=h.device, dtype=torch.bool).triu(1)
        for i, mode in enumerate(("self", "shared", *self.modes)):
            if i == 0:
                kv = h
            elif i == 1:
                kv = aggregate(h, owner).expand_as(h)
            else:
                e, m = encoder
                kv = e if mode == "per" else aggregate(e, m).expand_as(e)
            y = self.attn[i](
                h,
                kv,
                kv,
                attn_mask=mask if i < 2 else None,
                key_padding_mask=padding if i >= 2 else None,
                need_weights=False,
            )[0]
            h = self.norms[i](h + self.drop(y))
        return self.norms[-1](h + self.drop(self.ffn(h)))


def evaluate(expr, trace, loop=0):
    """Truth at every position of a finite prefix followed by an infinite loop."""
    if not 0 <= loop < len(trace):
        raise ValueError("invalid cycle entry")
    if isinstance(expr, int):
        return trace[:, expr].bool()
    op, *args = expr
    if op == "true":
        return trace.new_ones(len(trace), dtype=torch.bool)
    a, *rest = [evaluate(x, trace, loop) for x in args]

    def shift(x):
        return torch.cat((x[1:], x[loop : loop + 1]))

    if op == "not":
        return ~a
    if op == "X":
        return shift(a)
    (b,) = rest
    if op == "U":
        out = b
        for _ in range(len(trace)):
            out = b | (a & shift(out))
        return out
    return {"and": a & b, "or": a | b, "iff": a == b, "xor": a ^ b}[op]


def inverse_predictions(predictions, permutation):
    return permutation.argsort(dim=-1).gather(-1, predictions)
