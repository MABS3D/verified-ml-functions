"""Heddes et al., ICML 2025, GRN-v1/v2/v3 and DCA. No depth softmax here."""
import math
import torch
from torch import nn


class GRN(nn.Module):
    def __init__(self,d,n,version=3):
        super().__init__()
        if version not in (1,2,3) or min(d,n)<1:raise ValueError("Invalid GRN")
        self.b=nn.Parameter(torch.ones(n,1 if version==1 else d))
        self.w=nn.Parameter(torch.zeros(d)) if version==3 else None
    def forward(self,s):
        if s.size(-2)!=self.b.size(0):raise ValueError("Wrong number of depth sources")
        b=self.b
        if self.w is not None:b=b+(s@self.w).relu().unsqueeze(-1)
        return (b*s).sum(-2)


class DeepCrossAttention(nn.Module):
    def __init__(self,d,n):
        super().__init__()
        self.branches=nn.ModuleList([GRN(d,n) for _ in range(3)])
    def forward(self,s,attention):
        # The supplied attention owns its ordinary learned Q/K/V projections.
        return attention(*(branch(s) for branch in self.branches))

class DCADecoder(nn.Module):
    """Fig. 4. attention takes normalized q/k/v and includes the causal token mask."""
    def __init__(self,d,n,attention,feedforward):
        super().__init__()
        self.mix=DeepCrossAttention(d,n)
        self.norms=nn.ModuleList(nn.LayerNorm(d) for _ in range(4))
        self.attention=attention
        self.ff=feedforward
    def forward(self,s):
        q,k,v=(g(s) for g in self.mix.branches)
        a=self.attention(self.norms[0](q),self.norms[1](k),self.norms[2](v))
        return a+self.ff(self.norms[3](q+a))


def history(embedding, outputs, last_k=None):
    if last_k is not None and last_k<0:raise ValueError("Negative history")
    seq=list(reversed(outputs))
    if last_k is not None and len(seq)>last_k:
        seq=seq[:last_k]+[sum(seq[last_k:])]
    return torch.stack([*seq,embedding],-2)


def bounds(A,rank):
    """Eq. 4.2 numerical expressions. 'printed' is an expression, no certified guarantee."""
    A=A.double();d=A.size(-1)
    if A.shape!=(d,d) or not 0<=rank<d:raise ValueError("Square matrix and collective rank < d required")
    x=A-torch.eye(d,device=A.device,dtype=A.dtype)
    u,s,vh=torch.linalg.svd(x)
    tail=x-(u[:,:rank]*s[:rank])@vh[:rank]
    p=u[:,rank:]@u[:,rank:].T
    t=tail.trace();q=tail.diag().square().sum();f=tail.square().sum()
    c=t*t/(d-rank)
    b1=tail-t*p/(d-rank); b2=tail-torch.diag(tail.diag())
    v1,v2=(torch.linalg.eigvalsh((b+b.T)/2)[-1] for b in (b1,b2))
    expr=lambda den:f-torch.maximum(c+v1.square()/den,q+v2.square()/den)
    return dict(residual=f,grn1=c.neg()+f,grn2=f-torch.maximum(c,q),
                grn3_printed=expr(math.pi*(d+1)),delta=tail)


def b6(dim, squared_norm, *, published=False):
    return squared_norm*(dim+(1 if published else 2))/2

def b7(w):
    n=w.norm()
    if n==0:return w.new_zeros((w.numel(),w.numel()))
    return (n*torch.eye(w.numel(),device=w.device,dtype=w.dtype)+torch.outer(w,w)/n)/math.sqrt(2*math.pi)

def gaussian_risk(B,w,*,published=False):
    n=w.norm()
    quadratic=(w@B@w)/torch.where(n>0,n,torch.ones_like(n))
    return B.square().sum()+b6(len(w),w.square().sum(),published=published)-math.sqrt(2/math.pi)*(n*B.trace()+quadratic)

def theoretical_costs(d,t,r):
    base,tri=2*d*r,t*(t-1)//2
    return base,base+tri,base+d*tri,base+d*(tri+t)

def printed_tradeoffs(d,r,lo,hi):
    if not (d>1 and 0<lo<=hi and 0<=r<d):raise ValueError("Outside the stated regime")
    k=lo/hi;xi=1/(math.pi*(d*d-1))
    e=math.sqrt(((k*(1+xi)-xi)**2+xi)/(1+xi))
    f=lambda a,b:(1+a*(math.sqrt(a*a+b)-a))**2
    c=(d-r)*lo**2;v=hi**2-lo**2
    return dict(thresholds=(f(k,1)-1,f(k,d)-1,f(e,d)-1.6),
                gains=(c-(math.sqrt(d+r)-math.sqrt(d))**2*v,c-(math.sqrt(1+r)-1)**2*v,
                       (d-1/(math.pi*(d+1))-r)*lo**2+hi**2/(2*math.pi*(d+1))-(math.sqrt(1.6+r)-1)**2*v),
                reduced_ranks=tuple((r-d*a*a)/(1-a*a) if a!=1 else None for a in (k,e)))
