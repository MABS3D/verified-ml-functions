"""Kimi team, arXiv:2603.15031. Full/block/serial and two-phase reference."""
import torch
from torch import nn
from Papers.Engram.pytorch.engram import rms, accumulator


class AttnRes(nn.Module):
    def __init__(self,d,eps=1e-6):
        super().__init__()
        self.query=nn.Parameter(torch.zeros(d))
        self.gain=nn.Parameter(torch.ones(d))
        self.eps=eps

    def scores(self,s):
        return (accumulator(rms(s,self.gain,self.eps))*self.query).sum(-1)

    def forward(self,sources):
        s=torch.stack(tuple(sources),-2)
        return (self.scores(s).softmax(-1)[...,None]*accumulator(s)).sum(-2).to(s.dtype)


def _merge(inter, v, logit):
    m,z,num=inter
    p=torch.maximum(m,logit)
    a,b=(m-p).exp(),(logit-p).exp()
    return (a[...,None]*num+b[...,None]*v)/(a*z+b)[...,None]


def block_forward(embedding, sites, layers, last, size, two_phase=False):
    """size counts sublayers. size=1 is Full AttnRes. The last partial block is valid."""
    if size<1 or len(sites)!=len(layers):raise ValueError("Invalid block layout")
    bank=[embedding]
    for base in range(0,len(layers),size):
        group=sites[base:base+size]
        if two_phase:
            s=torch.stack(bank,-2)
            # Per-site gains can differ. Fold those gains into the stacked queries.
            eps=group[0].eps
            if any(r.eps!=eps for r in group):raise ValueError("Batched phase needs one common epsilon")
            x=accumulator(s)
            normalized=x*(x.square().mean(-1,keepdim=True)+eps).rsqrt()
            q=torch.stack([r.gain*r.query for r in group]).to(x.dtype)
            logits=torch.einsum("...nd,gd->...gn",normalized,q)
            peak=logits.amax(-1); e=(logits-peak[...,None]).exp()
            mass=e.sum(-1); numer=e@x
        part=None
        for i,site in enumerate(group):
            if two_phase:
                stats=(peak[...,i],mass[...,i],numer[...,i,:])
                h=(stats[2]/stats[1][...,None] if part is None else
                   _merge(stats,accumulator(part),site.scores(part))).to(embedding.dtype)
            else:
                h=site(bank if part is None else [*bank,part])
            val=layers[base+i](h)
            part=val if part is None else part+val
        bank.append(part)
    return last(bank)


def costs(P,V,per_rank,d,N,S):
    if min(P,V,per_rank,d,N,S)<1:raise ValueError("Positive integer dimensions required")
    c=P*V; L=N*S
    return dict(naive=c*(c-1)//2*per_rank*d,cached=(P*(P-1)//2+(V-1)*P**2)*per_rank*d,
                inter_reads=L*d*(N-1),inter_writes=L*d,intra_reads_per_block=S*(S-1)*d,
                full_reads=L*(N+S-2)*d,full_writes=2*L*d,full_io_per_layer=(N+S)*d,
                block_reads_per_layer=(N/S+3)*d,block_writes_per_layer=2*d)


def hc_weight(beta,alpha,transitions):
    for A in reversed(transitions):alpha=A@alpha
    return beta@alpha
def highway_weight(first, subsequent):
    for g in subsequent:first=first*(1-g)
    return first
def residual_vjp(up,jacobians):
    for j in reversed(jacobians):up=up+up@j
    return up
def ttt(w,grad,eta):return w-eta*grad
def linear_store(state,k,v):return state+k[...,None]*v[...,None,:]
def fitted(compute):
    return tuple(a*compute**-b for a,b in [(1.891,.057),(1.870,.058),(1.865,.057)])
