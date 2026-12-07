"""Cheng et al., arXiv:2601.07372v2, equations 1–9. Tables follow nn.Embedding conventions."""
from __future__ import annotations

import math
import random
import re
import unicodedata
from itertools import accumulate
from typing import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def compression(decoded: Sequence[str], pieces: Sequence[str] | None = None) -> Tensor:
    """Surjection on canonical decoded text. Preserve incomplete byte tokens by identity."""
    if not decoded or (pieces is not None and len(decoded) != len(pieces)):
        raise ValueError("Supply the decoded vocabulary in token-ID order")
    seen = {}
    ids = []
    for i, t in enumerate(decoded):
        if "\ufffd" in t:
            key = ("byte", pieces[i] if pieces is not None else i)
        else:
            s = unicodedata.normalize("NFD", unicodedata.normalize("NFKC", t))
            s = "".join(c for c in s if unicodedata.category(c) != "Mn").lower()
            s = re.sub(r"[ \t\r\n]+", " ", s)
            key = ("text", " " if s == " " else (s.strip() or t))
        ids.append(seen.setdefault(key, len(seen)))
    return torch.tensor(ids, dtype=torch.long)


def prime_slots(start: int, count: int) -> list[int]:
    """Small deterministic setup operation, outside the training graph."""
    sizes = []
    n = max(2, start)
    while len(sizes) < count:
        if all(n % d for d in range(2, math.isqrt(n) + 1)):
            sizes.append(n)
        n += 1
    return sizes


def accumulator(x: Tensor) -> Tensor:
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def rms(x: Tensor, gain: Tensor, eps: float) -> Tensor:
    y = accumulator(x)
    return (gain.to(y.dtype) * y * (y.square().mean(-1, keepdim=True) + eps).rsqrt()).to(x.dtype)


def _lag(x: Tensor, n: int, fill: int | float = 0) -> Tensor:
    if n == 0:
        return x
    # Works for T < n and arbitrary trailing dimensions.
    return torch.cat((torch.full_like(x[:, :n], fill), x[:, :-n]), dim=1)


def pack_segments(doc_ids: Tensor) -> Tensor:
    """Number contiguous runs. An ID may reappear later without linking two documents."""
    return F.pad((doc_ids[:, 1:] != doc_ids[:, :-1]).long(), (1, 0)).cumsum(1)


class Engram(nn.Module):
    """Single or multi-stream Engram, adds its result to h as in section 2.3.
    Input h has shape [B,T,D] or [B,T,M,D]. Hash arithmetic stays on the training device.
    """
    def __init__(self, canon: Tensor, d: int, *, heads: int = 8, max_order: int = 3,
                 width: int = 64, table_start: int = 439450, kernel: int = 4,
                 branches: int = 1, eps: float = 1e-6, seed: int = 17, sparse: bool = True):
        super().__init__()
        if min(d, heads, width, branches, kernel) < 1 or max_order < 2 or eps <= 0:
            raise ValueError("Invalid Engram dimensions or epsilon")
        c = canon.detach().cpu().long()
        if c.ndim != 1 or not c.numel() or not torch.equal(c.unique(sorted=True), torch.arange(int(c.max()) + 1,device=c.device)):
            raise ValueError("Canonical IDs must be a surjection onto [0,C)")
        self.pad = int(c.max()) + 1
        self.register_buffer("canon", c.clone())
        self.d, self.h, self.n, self.w, self.b, self.eps = d, heads, max_order, kernel, branches, eps
        sizes = prime_slots(table_start, (max_order - 1) * heads)
        self.register_buffer("slots", torch.tensor(sizes).reshape(-1, heads))
        self.register_buffer("offsets", torch.tensor([0] + list(accumulate(sizes[:-1]))))
        rand = random.Random(seed)
        bound = (2**63 - 1) // self.pad
        self.register_buffer("mult", torch.tensor([2 * rand.randrange((bound + 1)//2) + 1 for _ in range(max_order)]))
        self.table = nn.Embedding(sum(sizes), width, sparse=sparse)
        memory_dim = len(sizes) * width
        self.value = nn.Linear(memory_dim, d, bias=False)
        self.key = nn.Linear(memory_dim, branches*d, bias=False)
        self.gq, self.gk, self.gc = (nn.Parameter(torch.ones(branches, d)) for _ in range(3))
        self.taps = nn.Parameter(torch.zeros(kernel, branches, d))
        nn.init.normal_(self.table.weight, std=0.02)

    def addresses(self, ids: Tensor, runs: Tensor | None = None) -> Tensor:
        # F.embedding validates raw IDs including negatives; no Python scalar extraction on CUDA.
        x = self.canon.index_select(0, ids.reshape(-1)).reshape_as(ids)
        mix = x * self.mult[0]
        groups = []
        for lag in range(1, self.n):
            prev = _lag(x, lag, self.pad)
            if runs is not None:
                prev = torch.where(runs == _lag(runs, lag, -1), prev, self.pad)
            mix = mix ^ (prev * self.mult[lag])
            groups.append(mix.unsqueeze(-1) % self.slots[lag-1])
        return torch.cat(groups, dim=-1) + self.offsets

    def forward(self, h: Tensor, ids: Tensor, docs: Tensor | None = None) -> Tensor:
        single = h.ndim == 3
        state = h.unsqueeze(2) if single else h
        if ids.ndim != 2 or h.shape[:2] != ids.shape or state.shape[2:] != (self.b, self.d):
            raise ValueError("Incompatible hidden state or token IDs")
        if docs is not None and docs.shape != ids.shape:
            raise ValueError("Incompatible document IDs")
        runs = pack_segments(docs) if docs is not None else None
        e = self.table(self.addresses(ids, runs)).flatten(-2)                  # 1–2
        k = self.key(e).unflatten(-1, (self.b, self.d))
        v = self.value(e).unsqueeze(2)                                         # 3
        qn = accumulator(rms(state, self.gq, self.eps))
        kn = accumulator(rms(k, self.gk, self.eps))
        gate = torch.sigmoid((qn * kn).sum(-1, keepdim=True) / math.sqrt(self.d))
        u = gate.to(v.dtype) * v                                               # 4,6
        normed = rms(u, self.gc, self.eps)
        conv = normed * self.taps[0].to(normed.dtype)
        for tap in range(1, self.w):
            lag = tap * self.n
            z = _lag(normed, lag)
            if runs is not None:
                z = torch.where((runs == _lag(runs, lag, -1))[:, :, None, None], z, 0.)
            conv = conv + z * self.taps[tap].to(normed.dtype)
        out = state + (F.silu(conv) + u).to(state.dtype)                        # 5
        return out.squeeze(2) if single else out


def allocate(total: float, active: float, rho: float):
    if not (0 <= active <= total and 0 <= rho <= 1):
        raise ValueError("Invalid inactive-parameter allocation")
    return rho*(total-active), (1-rho)*(total-active)


def _hsic(k: Tensor, l: Tensor) -> Tensor:
    m = k.size(-1)
    if m < 4:
        raise ValueError("Unbiased HSIC needs at least four observations per minibatch")
    eye = torch.eye(m, dtype=torch.bool, device=k.device)
    a, b = k.masked_fill(eye, 0), l.masked_fill(eye, 0)
    return ((a*b.transpose(-2, -1)).sum((-2, -1)) +
            a.sum((-2,-1))*b.sum((-2,-1))/((m-1)*(m-2)) -
            2*(a.sum(-1)*b.sum(-1)).sum(-1)/(m-2))/(m*(m-3))


def cka(x: Tensor, y: Tensor) -> Tensor:
    """[minibatches, samples, features] or [samples, features]; NaN for degeneracy."""
    if x.shape[:-1] != y.shape[:-1] or x.ndim not in (2,3):
        raise ValueError("Provide paired feature matrices or minibatches")
    x, y = x.double(), y.double()
    k, l = x @ x.mT, y @ y.mT
    xx, yy = _hsic(k,k).sum(), _hsic(l,l).sum()
    return torch.where((xx > 0) & (yy > 0), _hsic(k,l).sum() / (xx*yy).sqrt(), torch.nan)


def alignment(scores: Tensor, k: int = 5) -> Tensor:
    """Last axis lists baseline layers for one Engram layer, numbered from one."""
    if not 1 <= k <= scores.shape[-1]:
        raise ValueError("Top-k out of range")
    ids = scores.argsort(descending=True, stable=True)[..., :k]
    w = scores.gather(-1, ids)
    return (w*(ids+1)).sum(-1) / w.sum(-1)


def lens_kl(p_state: Tensor, q_state: Tensor, head: Tensor) -> Tensor:
    """KL(p||q) per token. Pass the layer and reference states in the desired order."""
    lp, lq = ((accumulator(s) @ accumulator(head).mT).log_softmax(-1) for s in (p_state, q_state))
    return (lp.exp()*(lp-lq)).sum(-1)


def retained(ablated: float, baseline: float) -> float:
    return 100*ablated/baseline if baseline else float("nan")
