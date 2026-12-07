"""Gaussian witnesses attainable by the literal shared-gate GRN-v3.
Research diagnostics, separate from the training graph.
"""
import math
import torch
from Papers.DeepCrossAttention.pytorch.dca import GRN,history
from Papers.DeepCrossAttention.pytorch.dca_base import gated_factors

def reachable_choices(A,rank):
    if A.ndim!=2 or A.size(0)!=A.size(1) or not A.is_floating_point() or not 0<=rank<A.size(0):
        raise ValueError("Square floating matrix and rank in [0,d) required")
    x=A.double();d=x.size(0);eye=torch.eye(d,device=x.device,dtype=x.dtype)
    Z=x-eye;u,s,vh=torch.linalg.svd(Z);Q=u[:,:rank];N=u[:,rank:]
    M0=(Q*s[:rank])@vh[:rank];delta=Z-M0;alpha=1+delta.trace()/(d-rank)
    def candidate(D,M):
        B=x-D-M
        restricted=N.T@((B+B.T)/2)@N
        eig,U=torch.linalg.eigh(restricted)
        q=(B.trace()+eig[-1]).clamp_min(0);a=math.sqrt(2/math.pi)*q/(d+2)
        w=(N@U[:,-1])*a
        return dict(D=D,M=M,w=w,radius=a,
                    risk=B.square().sum()-q.square()/(math.pi*(d+2)))
    one=candidate(alpha*eye,M0+(1-alpha)*(Q@Q.T))
    two=candidate(eye+torch.diag(delta.diagonal()),M0)
    return one,two,torch.minimum(one["risk"],two["risk"])

def construct(witness,budgets,*,atol=1e-10):
    """Build literal §3 GRN-v3 modules for frozen analytic witness parameters."""
    D,M,w=(witness[k] for k in ("D","M","w"))
    if not torch.allclose(D,torch.diag(D.diagonal()),atol=atol,rtol=0.) or (M.T@w).norm().item()>atol:
        raise ValueError("Expected diagonal D and a final query annihilating the range of M")
    d=M.size(0);parts=gated_factors(M,budgets,atol)
    gates=torch.nn.ModuleList(GRN(d,i+1,3).to(M) for i in range(len(parts)+1))
    with torch.no_grad():
        for g in list(gates)[:-1]:g.b.zero_();g.b[-1].fill_(1)
        gates[-1].b[-1].copy_(D.diagonal());gates[-1].w.copy_(w)
    return parts,gates

def read(x,parts,gates):
    outputs=[]
    for p,g in zip(parts,gates[:-1],strict=True):
        outputs.append(g(history(x,outputs))@p.T)
    return gates[-1](history(x,outputs))
