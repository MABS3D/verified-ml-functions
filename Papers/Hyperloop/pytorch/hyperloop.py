"""Zeitoun et al. v3. Diagonal, loop-specific hyper-connections around a shared block."""
import torch
from torch import nn
from Papers.Engram.pytorch.engram import accumulator


class LoopBoundary(nn.Module):
    def __init__(self,n,d,eps=1e-6):
        super().__init__()
        self.n,self.d,self.eps=n,d,eps
        self.proj=nn.Linear(n*d,3*n,bias=False)
        self.alpha=nn.Parameter(torch.full((3,1),.01))
        self.bias=nn.Parameter(torch.zeros(3,n))
        self.embedding=nn.Parameter(torch.zeros(d))
    def gates(self,s):
        x=accumulator(s.flatten(-2))
        x=x*(x.square().mean(-1,keepdim=True)+self.eps).rsqrt()
        z=self.proj(x.to(s.dtype)).unflatten(-1,(3,self.n))
        pre,post,res=(z*self.alpha.to(z.dtype)+self.bias.to(z.dtype)).sigmoid().unbind(-2)
        return pre,2*post,res
    def forward(self,s,core):
        pre,post,res=self.gates(s)
        new=core((pre.unsqueeze(-1)*s).sum(-2))+self.embedding.to(s.dtype)
        return res.unsqueeze(-1)*s+post.unsqueeze(-1)*new.unsqueeze(-2)


class Hyperloop(nn.Module):
    def __init__(self,core,n,d,max_k=3):
        super().__init__()
        self.core=core
        self.n=n
        self.boundaries=nn.ModuleList(LoopBoundary(n,d) for _ in range(max_k))
    def forward(self,begin_state,k):
        if not 1<=k<=len(self.boundaries):raise ValueError("Invalid loop count")
        s=begin_state.unsqueeze(-2).expand(*begin_state.shape[:-1],self.n,begin_state.size(-1))
        for i in range(k):s=self.boundaries[i](s,self.core)
        return s.mean(-2)


def calibration_hessian(inputs):
    mats=[accumulator(x.flatten(0,-2)) for x in inputs]
    if not mats:raise ValueError("At least one loop required")
    return 2*sum(x.T@x for x in mats)
