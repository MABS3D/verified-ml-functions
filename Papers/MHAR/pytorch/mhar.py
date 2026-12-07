"""Luo et al. v2, depth routing. Source shape [..., N, D], never softmax over time."""
from collections.abc import Sequence
import torch
from torch import Tensor, nn
from Papers.Engram.pytorch.engram import accumulator, rms


class MHAR(nn.Module):
    def __init__(self, d: int, heads: int = 4, eps: float = 1e-6, *, residual: bool = False, gate_init: float = 0.01):
        super().__init__()
        if heads < 1 or d < 1 or d % heads or eps <= 0:
            raise ValueError("Positive width divisible by head count required")
        self.heads, self.width, self.eps, self.residual = heads, d//heads, eps, residual
        self.query = nn.Parameter(torch.zeros(heads, self.width))
        self.gain = nn.Parameter(torch.ones(d))
        if residual:
            self.gate = nn.Parameter(torch.full((d,), float(gate_init)))

    def parts(self, s: Tensor):
        if s.size(-2)==0 or s.size(-1)!=self.gain.numel():
            raise ValueError("A routing site needs at least one source with the configured width")
        keys = rms(s, self.gain, self.eps).unflatten(-1, (self.heads,self.width))
        v = s.unflatten(-1,(self.heads,self.width))
        logits = (accumulator(keys)*self.query.to(accumulator(keys).dtype)).sum(-1)
        return logits, v

    def forward(self, sources: Tensor | Sequence[Tensor]) -> Tensor:
        s = sources if isinstance(sources,Tensor) else torch.stack(tuple(sources), -2)
        logits, v = self.parts(s)
        read = (logits.softmax(-2).unsqueeze(-1)*accumulator(v)).sum(-3).flatten(-2).to(s.dtype)
        return delta(s[..., -1, :], self.gate.to(s.dtype), read) if self.residual else read

    def online(self, sources: Tensor) -> Tensor:
        """Online softmax sufficient statistics, one source at a time (Appendix E)."""
        if not sources.size(-2): raise ValueError("Empty history")
        peak = mass = total = None
        for s in sources.unbind(-2):
            l, v = self.parts(s.unsqueeze(-2))
            l, v = l.squeeze(-2), accumulator(v.squeeze(-3))
            if peak is None:
                peak, mass, total = l, torch.ones_like(l), v
            else:
                nxt = torch.maximum(peak, l)
                a, b = (peak-nxt).exp(), (l-nxt).exp()
                total, mass, peak = total*a.unsqueeze(-1)+v*b.unsqueeze(-1), mass*a+b, nxt
        out = (total/mass.unsqueeze(-1)).flatten(-2).to(sources.dtype)
        return delta(sources[..., -1, :], self.gate.to(sources.dtype), out) if self.residual else out

    def vjp(self, s: Tensor, dy: Tensor):
        """Analytic Appendix E reference for real arithmetic, independent of autograd."""
        if self.residual:
            raise ValueError("Analytic vjp applies to plain routing (residual=False)")
        logits, v = self.parts(s)
        v = accumulator(v)
        up = accumulator(dy).reshape(*dy.shape[:-1],1,self.heads,self.width)
        w = logits.softmax(-2)
        z = (up*v).sum(-1)
        dl = w*(z-(w*z).sum(-2,keepdim=True))
        x = accumulator(s)
        r = (x.square().mean(-1,keepdim=True)+self.eps).rsqrt()
        dk = (dl.unsqueeze(-1)*self.query).flatten(-2)
        gdk = self.gain*dk
        ds = r*gdk - r.pow(3)*(x*gdk).mean(-1,keepdim=True)*x + (w.unsqueeze(-1)*up).flatten(-2)
        dquery = (dl.unsqueeze(-1)*(r*x*self.gain).reshape_as(v)).reshape(-1,self.heads,self.width).sum(0)
        dgain = (dk*r*x).reshape(-1,x.size(-1)).sum(0)
        return ds,dquery,dgain

    def disagreement(self, s: Tensor) -> Tensor:
        l,_ = self.parts(s)
        loga = l.log_softmax(-2)
        shared = l.sum(-1,keepdim=True).log_softmax(-2)
        return (loga.exp()*(loga-shared)).sum(-2).mean()

def delta(partial, gate, read): return partial + gate*read

def replacement(embedding, sites, sublayers, final_site):
    if len(sites)!=len(sublayers): raise ValueError("Each sublayer has its own routing site")
    history = [embedding]
    for route, f in zip(sites,sublayers):
        history.append(f(route(history)))
    return final_site(history)

def collinearity(s):
    if s.size(-2)<2: raise ValueError("At least two sources")
    n=s.size(-2)
    s=s/s.norm(dim=-1,keepdim=True)
    gram=s@s.mT
    return (gram.sum((-1,-2))-gram.diagonal(dim1=-2,dim2=-1).sum(-1))/(n*(n-1))

def head_deviation(weights):
    # Token-averaged weights, last axis heads.
    return weights-weights.mean(-1,keepdim=True)

def equivalent_compute(base_loss, new_loss, exponent):
    return (base_loss/new_loss)**(1/exponent)

def power_loss(amplitude, compute, exponent):
    return amplitude*compute**(-exponent)
