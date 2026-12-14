"""N-gram per-layer embedding. Shared hashes, exact unigram, one read per table."""
from __future__ import annotations

import math
import random
from itertools import accumulate

import torch
from torch import nn
from torch.nn import functional as F


def prime_rows(start, count):
    if start < 2:
        raise ValueError("table start must be >= 2")
    result = []
    while len(result) < count:
        if all(start % i for i in range(2, math.isqrt(start)+1)):
            result.append(start)
        start += 1
    return result


def _rms(x, gain, eps):
    acc = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    return (gain * acc * torch.rsqrt(acc.square().mean(-1, keepdim=True)+eps)).to(x.dtype)


class Readout(nn.Module):
    def __init__(self, hidden, width, context, scalar, eps):
        super().__init__()
        self.wg = nn.Linear(hidden, 1 if scalar else width, bias=False)
        self.wo = nn.Linear(width, hidden, bias=False)
        self.wc = nn.Linear(hidden, width, bias=False) if context else None
        self.gc = nn.Parameter(torch.ones(width)) if context else None
        self.go = nn.Parameter(torch.ones(hidden))
        self.eps = eps

    def forward(self, h, embedding, tau):
        z = F.gelu(self.wg(h))
        u = tau.to(z.dtype)
        if self.wc is not None:
            c = _rms(self.wc(embedding), self.gc, self.eps)
            u = (u+c)/math.sqrt(2)
        return h + _rms(self.wo(z*u), self.go, self.eps).to(h.dtype)


class NGramPLE(nn.Module):
    """lookup(ids, docs) returns [batch, length, sites, width]. Site numbers start at 0."""
    def __init__(self, canon, hidden, *, sites=1, unigram_width=64, head_width=16, heads=4,
                 table_start=4093, context=True, scalar=False, seed=17, eps=1e-6):
        super().__init__()
        c = canon.detach().cpu().long()
        if c.ndim != 1 or not c.numel() or not torch.equal(c.unique(), torch.arange(int(c.max())+1, device=c.device)):
            raise ValueError("expected contiguous canonical classes starting at zero")
        if min(hidden, sites, unigram_width, head_width, heads, eps) <= 0:
            raise ValueError("positive dimensions and epsilon required")
        self.pad, self.sites, self.heads = int(c.max())+1, sites, heads
        self.width = unigram_width + 2*heads*head_width
        self.register_buffer("canon", c.clone())
        sizes = prime_rows(table_start, 2*heads)
        self.register_buffer("slots", torch.tensor(sizes, dtype=torch.long).view(2, heads))
        self.register_buffer("offsets", torch.tensor([0]+list(accumulate(sizes[:-1])), dtype=torch.long))
        rng = random.Random(seed)
        bound = ((2**63-1)//self.pad+1)//2
        salts = [2*rng.randrange(bound)+1 for _ in range(3*heads)]
        self.register_buffer("salts", torch.tensor(salts, dtype=torch.long).view(3, heads))
        self.unigram = nn.Embedding(len(c), sites*unigram_width)
        self.table = nn.Embedding(sum(sizes), sites*head_width)
        self.layers = nn.ModuleList(Readout(hidden, self.width, context, scalar, eps) for _ in range(sites))
        nn.init.normal_(self.unigram.weight, std=.02)
        nn.init.normal_(self.table.weight, std=.02)

    def addresses(self, ids, docs=None):
        if ids.ndim != 2 or (docs is not None and docs.shape != ids.shape):
            raise ValueError("ids and document IDs must have shape [batch, tokens]")
        x = self.canon.index_select(0, ids.reshape(-1)).view_as(ids)
        runs = None if docs is None else F.pad((docs[:, 1:] != docs[:, :-1]).long(), (1, 0)).cumsum(1)
        code = x.unsqueeze(-1) * self.salts[0]
        chunks = []
        for i in (1, 2):
            lag = F.pad(x, (i, 0), value=self.pad)[:, :x.size(1)]
            if runs is not None:
                same = runs == F.pad(runs, (i, 0), value=-1)[:, :x.size(1)]
                lag = torch.where(same, lag, self.pad)
            code = code ^ (lag.unsqueeze(-1)*self.salts[i])
            chunks.append(code % self.slots[i-1])
        return torch.cat(chunks, -1) + self.offsets

    def lookup(self, ids, docs=None):
        uni = self.unigram(ids).unflatten(-1, (self.sites, -1))
        rows = self.table(self.addresses(ids, docs)).unflatten(-1, (self.sites, -1))
        return torch.cat((uni, rows.transpose(-2, -3).flatten(-2)), -1) * math.sqrt(self.width)

    def write(self, h, embedding, features, site):
        return self.layers[site](h, embedding, features[..., site, :])

    def forward(self, h, embedding, ids, docs=None, site=0):
        return self.write(h, embedding, self.lookup(ids, docs), site)


def lion_update(w, m, g, lr, decay=0., betas=(.95, .98)):
    b1, b2 = betas
    return w*(1-lr*decay)-lr*(b1*m+(1-b1)*g).sign(), b2*m+(1-b2)*g


class TableLion(torch.optim.Optimizer):
    """Dense Lion, including unobserved rows. Chunking bounds temporary storage."""
    def __init__(self, memory, lr, weight_decay=0., betas=(.95, .98)):
        if lr < 0 or weight_decay < 0 or any(not 0 <= b < 1 for b in betas):
            raise ValueError("invalid Lion settings")
        groups = [dict(params=[memory.unigram.weight], scale=1., weight_decay=weight_decay),
                  dict(params=[memory.table.weight], scale=5., weight_decay=0., lr=5*lr)]
        super().__init__(groups, dict(lr=lr, betas=betas))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise ValueError("dense Lion requires dense gradients")
                state = self.state[p]
                if not state:
                    state["m"] = torch.zeros_like(p)
                for w, m, g in zip(p.split(16384), state["m"].split(16384), p.grad.split(16384)):
                    nw, nm = lion_update(w, m, g, group["lr"], group["weight_decay"], group["betas"])
                    w.copy_(nw)
                    m.copy_(nm)
        return loss


def dense_loss(n):
    return 1.087 + .436*n**(-.43)


def equivalent(loss):
    return (.436/(loss-1.087))**(1/.43)


def lift_ratio(n, total):
    z = ((total-n)/n)**.63
    return 1+.87*n**.12*z/(z+4.2**.63)


def probe(h, y, key):
    return torch.sigmoid(F.cosine_similarity(h, key, dim=-1)+3), y.norm(dim=-1)/h.norm(dim=-1)


def engram_gate(h, key, value, eps=1e-6):
    score = (_rms(h, 1, eps)*_rms(key, 1, eps)).sum(-1, keepdim=True)/math.sqrt(h.size(-1))
    return score.sigmoid()*value


def statistics(y, pred):
    u, v = y-y.mean(-1, keepdim=True), pred-pred.mean(-1, keepdim=True)
    return F.cosine_similarity(u, v, dim=-1), 1-(y-pred).square().sum(-1)/u.square().sum(-1)


def combined_lift(expert_increment, table_increment):
    return 1+expert_increment+table_increment


def table_params(memory):
    return memory.table.weight.numel()+memory.unigram.weight.numel()
