"""Geiping et al. v2, recurrent depth with fixed input injection and truncated BPTT."""
import math
import torch
from torch import nn

def sample_depth(mean_rate,sigma, generator=None):
    if mean_rate<=0 or sigma<0:raise ValueError("Invalid depth distribution")
    z=torch.randn((),generator=generator,dtype=torch.float64)
    rate=(math.log(mean_rate)-sigma*sigma/2+sigma*z).exp()
    return int(torch.poisson(rate,generator=generator))+1

def init_weight(t,d,depth,output=False):
    sd=(1/(5*d*depth) if output else 2/(5*d))**.5
    return nn.init.trunc_normal_(t,std=sd,a=-3*sd,b=3*sd)

class Sandwich(nn.Module):
    def __init__(self,d,attention,mlp,eps=1e-6):
        super().__init__();self.att,self.mlp=attention,mlp
        self.norm=nn.ModuleList(nn.RMSNorm(d,eps=eps) for _ in range(4))
    def forward(self,x):
        h=self.norm[1](x+self.att(self.norm[0](x)))
        return self.norm[3](h+self.mlp(self.norm[2](h)))

class Huginn(nn.Module):
    def __init__(self,vocab,d,pre,core,coda,eps=1e-6):
        super().__init__()
        self.E=nn.Embedding(vocab,d)
        self.pre,self.core,self.coda=pre,core,coda
        self.adapter=nn.Linear(d*2,d,bias=False);self.nc=nn.RMSNorm(d,eps=eps)
    def forward(self,ids,r,backprop_steps=8,s0=None):
        if r<1 or backprop_steps<1:raise ValueError("Positive depth and backprop steps")
        e=self.pre(self.E(ids)*math.sqrt(self.E.embedding_dim))
        if s0 is None:
            sd=math.sqrt(.4)
            s=nn.init.trunc_normal_(torch.empty_like(e),std=sd,a=-3*sd,b=3*sd)
        else:s=s0
        for i in range(r):
            with torch.set_grad_enabled(torch.is_grad_enabled() and i>=r-backprop_steps):
                s=self.nc(self.core(self.adapter(torch.cat((s,e),-1))))
        return torch.nn.functional.linear(self.nc(self.coda(s)),self.E.weight)

def cache_slot(step,budget):
    if step<0 or budget<1:raise ValueError("Invalid zero-based loop or budget")
    return step%budget
