"""Kim et al. v3; post-normalize the branch before adding the identity."""
import torch
from torch import nn
from Papers.Engram.pytorch.engram import rms,accumulator

class RMS(nn.Module):
    def __init__(self,d,eps=1e-6):super().__init__();self.gain=nn.Parameter(torch.ones(d));self.eps=eps
    def forward(self,x):return rms(x,self.gain,self.eps)

class PeriLN(nn.Module):
    def __init__(self,d,branch,eps=1e-6):
        super().__init__();self.input=RMS(d,eps);self.output=RMS(d,eps);self.branch=branch
    def forward(self,x,*args,**kwargs):return x+self.output(self.branch(self.input(x),*args,**kwargs))

def jacobian(x,gain,eps):
    a=accumulator(x)
    n=a.shape[-1]
    r=(a.square().mean(-1,keepdim=True)+eps).rsqrt()
    eye=torch.eye(n,device=x.device,dtype=a.dtype)
    return gain[...,None]*(r[...,None]*eye - (r**3/n)[...,None]*(a[...,None]*a[...,None,:]))

def last_weight_gradient(hidden,logits,label,J=None):
    delta=logits.softmax(-1)-torch.nn.functional.one_hot(label,logits.shape[-1])
    if J is not None:delta=(delta.unsqueeze(-2)@J).squeeze(-2)
    return hidden.unsqueeze(-1)*delta.unsqueeze(-2)

def slope_bound(h,a,gain):
    return 4*gain.abs().max()*a.shape[-1]**.5*h.norm(dim=-1)/a.norm(dim=-1)
