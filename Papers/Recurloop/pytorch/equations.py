"""Token-shifted recurrent passes and the paper's training cost model."""
import math
import torch
from torch.nn import functional as F


def shift(z):
    return F.pad(z[..., :-1, :], (0, 0, 1, 0))


def fuse(e, z, gate, project, alpha=1., eps=1e-6, mode="augmented"):
    norm = lambda x: F.rms_norm(x, (x.size(-1),), eps=eps)
    g = gate(norm(e)).sigmoid()
    a = e.square().mean(-1, keepdim=True).sqrt()*norm(project(z)*g)
    if mode == "separate":
        pair = e, alpha*a
    elif mode == "split":
        pair = (e+alpha*a/2,)*2
    elif mode == "augmented":
        pair = e, e+alpha*a
    else:
        raise ValueError(mode)
    return torch.stack(pair, -2)


def depths(batch, mean, generator=None):
    if mean <= 0:
        raise ValueError("depth mean must be positive")
    return torch.poisson(torch.full((batch,), float(mean)), generator=generator).long().clamp_min(1)


def recurrence(x, start, depth, tail, core, decay, inject):
    """Truncate the prefix separately per example, leaving every tail differentiable."""
    if len(depth) != x.size(0) or tail < 0:
        raise ValueError("depth must have one entry per example")
    j = inject(x)
    out = []
    for i, t in enumerate(depth):
        if int(t) < 1:
            raise ValueError("positive depth required")
        h = start[i:i+1]
        for r in range(int(t)):
            if r < t-tail:
                with torch.no_grad():
                    h = core(decay*h + j[i:i+1])
            else:
                h = core(decay*h + j[i:i+1])
        out.append(h)
    return torch.cat(out)


def passes(e, forward, count, noise=0., generator=None):
    if count < 1 or noise < 0:
        raise ValueError("invalid pass count or noise")
    h = [forward(e, torch.zeros_like(e))]
    for _ in range(1, count):
        eps = torch.empty_like(e).uniform_(-noise, noise, generator=generator) if noise else 0
        h.append(forward(e, shift(h[-1]+eps)))
    return h


def supervised(outputs, readout, target):
    if len(outputs) < 2:
        raise ValueError("no supervised pass")
    return torch.stack([F.cross_entropy(readout(h).flatten(0, 1), target.flatten())
                        for h in outputs[1:]]).mean()


def periodic(step):
    return 3 if step % 8 == 7 else 2


def work(layers, ts, tail):
    u = max(min(t, tail) for t in ts)
    v = max(t-min(t, tail) for t in ts)
    return layers*(2+v+u)+2*layers*(2+u)


def costs(layers, d, length, vocab, w):
    q = 24*d*d+4*length*d
    k = len(w)
    tf = 9*layers*q+6*d*vocab
    loop = q*w[0]+12*d*d+6*d*vocab
    recur = sum((q+56*d)*wp+24*d*d for wp in w)+(k-1)*6*d*vocab+k*6*d*d
    return tf, loop, recur


def cumulative(batch, cost, length, target):
    c = (batch*cost*length).sum(-1).cumsum(0)
    indices = torch.where(c >= target)[0]
    return c, (int(indices[0])+1 if len(indices) else None)


def regression(y, predictors):
    x = torch.cat((torch.ones_like(y[:, :1]), predictors), 1)
    return x @ torch.linalg.lstsq(x, y).solution


def diagnostics(y, pred):
    centered = (y-y.mean(0)).square().sum()
    return 1-(y-pred).square().sum()/centered, centered/y.square().sum()


def adjusted(a, b):
    return 100*(a-b)/(1-b)


def accounting(nll, nbytes, flops, seconds, peak, compute_ratio, baseline_mfu):
    mfu = flops/(seconds*peak)
    return nll/(nbytes*math.log(2)), mfu, compute_ratio*baseline_mfu/mfu


def mixed_resources(rate2, rate3, mem2, mem3):
    return 8/(7/rate2+1/rate3), max(mem2, mem3)


def cached_step(e, states, caches, forward, parallel=True):
    """Read the entire previous column before returning updated states and caches."""
    if len(caches) != len(states) or not states:
        raise ValueError("one cache per pass required")
    inputs = [torch.zeros_like(states[0]), *states[:-1]] if parallel else states[-1:]
    pairs = [forward(e, z, c) for z, c in zip(inputs, caches if parallel else caches[-1:])]
    return tuple(zip(*pairs))


def greedy(states, caches, forward, embed, head, eos, budget, parallel=True):
    out = []
    for j in range(budget):
        token = head(states[-1]).argmax(-1)
        out.append(token)
        if token.item() == eos or j+1 == budget:
            break
        states, caches = cached_step(embed(token), states, caches, forward, parallel)
    return out
