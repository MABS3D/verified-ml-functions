"""Last-loop branching. The branch axis precedes the vocabulary axis."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def hidden(embed, block, loops):
    x = block(embed)
    for _ in range(1, loops):
        x = block(x+embed)
    return x


def residual(x, attn, mlp, norm):
    x = x+attn(norm(x))
    return x+mlp(norm(x))


def weighted(losses, uniform=False):
    L = losses.size(-1)
    if uniform:
        return losses.mean(-1)
    w = torch.arange(1, L+1, device=losses.device, dtype=losses.dtype)
    return (losses*w).sum(-1)*2/(L*(L+1))


def mixture(logits, eta):
    return torch.logsumexp(logits.log_softmax(-1)+eta.log_softmax(-1).unsqueeze(-1), -2)


def diagnostics(loss, eta):
    log_pi = eta.log_softmax(-1)
    z = log_pi-loss
    return -z.logsumexp(-1), z.softmax(-1), loss.amin(-1), (-z).amin(-1)


def differential(loss, eta, dl, deta):
    r = diagnostics(loss, eta)[1]
    return (r*dl+(eta.softmax(-1)-r)*deta).sum(-1)


class FinalMixture(nn.Module):
    def __init__(self, d, branches=2, rho=.1, eps=1e-6):
        super().__init__()
        if branches < 1:
            raise ValueError("need a branch")
        self.norm = nn.RMSNorm(d, eps=eps)
        self.w_in = nn.Linear(d, d, bias=False)
        self.out = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(branches-1))
        self.gate = nn.Linear(d, branches)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        for layer in self.out:
            nn.init.normal_(layer.weight, std=rho/math.sqrt(d*.356))

    def forward(self, h, e, block, readout, ramp=1.):
        u = self.norm(h)
        v = F.silu(self.w_in(u))
        offsets = [torch.zeros_like(h)] + [ramp*layer(v) for layer in self.out]
        logits = torch.stack([readout(block(h+delta+e)) for delta in offsets], -2)
        return mixture(logits, self.gate(u))


def calibration(logp, temperature):
    return (logp/temperature).log_softmax(-1)


def ppl_change(loss, ref):
    return 100*torch.expm1(loss-ref)


def costs(d, f, n, length, loops, branches, readout):
    c = n*(2*(4*d*d+3*d*f)+2*d*(length+1))
    o = 2*branches*d*(d+1)
    p = loops-1+branches
    return (3*loops*(c+readout), 3*(p*(c+readout)+o), loops*c+readout,
            p*c+branches*readout+o, p/loops)


def schedule(step, start, n, loops, k, shared, factor):
    return (min(1., (step-start+1)/100), .02/math.sqrt(2*n*loops),
            shared+(loops-shared)*k, 2000683008+7999586304*factor)


def gaussian(mu, sigma, eps):
    return mu+sigma*eps


def local_objectives(c, ck, sigma, g, hessian, k):
    sq = g.square().sum(-1)
    tr = hessian.diagonal(dim1=-2, dim2=-1).sum(-1)
    return (c-ck*sigma*sq.sqrt(), c+sigma**2*tr/2, c+sigma**2*(tr-(1-1/k)*sq)/2)


def fisher_penalty(sigma, fisher, k):
    return sigma**2*fisher.diagonal(dim1=-2, dim2=-1).sum(-1)/(2*k)


def oracles(logits, eta, target):
    p = logits.softmax(-1)
    loss = -logits.log_softmax(-1)[..., target]
    nll, _, best, _ = diagnostics(loss, eta)
    return p.amax(-2).sum(-1), nll-best, best, loss.mean(-1)


def fisher(weights, gradients):
    return torch.einsum("...k,...ki,...kj->...ij", weights, gradients, gradients)


def boosted_weights(length, k):
    w = torch.arange(1., length+1)
    w[-1] *= k
    return w/w.sum()
