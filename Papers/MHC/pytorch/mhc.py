"""Xie et al. mHC, equations 3, 5–20."""
import math
import torch
from torch import nn
from Papers.Engram.pytorch.engram import accumulator

def sinkhorn(logits, steps=20):
    if steps<0 or logits.shape[-1]!=logits.shape[-2]:raise ValueError("Square matrix and nonnegative steps")
    z=accumulator(logits)
    for _ in range(steps):
        z=z-z.logsumexp(-2,keepdim=True)  # Tc then Tr
        z=z-z.logsumexp(-1,keepdim=True)
    return z.exp()

class MHC(nn.Module):
    def __init__(self,n,d,steps=20,eps=1e-6):
        super().__init__()
        self.n,self.d,self.steps,self.eps=n,d,steps,eps
        self.phi=nn.Parameter(torch.zeros(2*n+n*n,n*d))
        self.alpha=nn.Parameter(torch.full((3,),.01))
        self.bias=nn.Parameter(torch.cat([torch.zeros(2*n),torch.eye(n).flatten()*3]))
    def maps(self,x):
        flat=accumulator(x.flatten(-2))
        # Equations 14–16: one projection and one scalar RMS per token.
        with torch.autocast(device_type=x.device.type,enabled=False):
            z=torch.nn.functional.linear(flat,self.phi.to(flat.dtype))
            inv=(flat.square().mean(-1,keepdim=True)+self.eps).rsqrt()
            parts=z.split((self.n,self.n,self.n**2),-1)
            biases=self.bias.split((self.n,self.n,self.n**2))
            p,w,r=[a*inv*b+self_bias for a,b,self_bias in zip(parts,self.alpha,biases)]
            return p.sigmoid(),2*w.sigmoid(),sinkhorn(r.unflatten(-1,(self.n,self.n)),self.steps)
    def forward(self,x,layer):
        p,w,r=self.maps(x)
        v=layer((p.unsqueeze(-1)*x).sum(-2).to(x.dtype))
        # Explicit FP32 reductions for BF16 residual streams.
        with torch.autocast(device_type=x.device.type,enabled=False):
            return (r@accumulator(x)+w.unsqueeze(-1)*v.unsqueeze(-2)).to(x.dtype)

def unroll(initial, residual_maps, writes):
    x=initial
    if len(writes)!=len(residual_maps):raise ValueError("One write per map")
    for a,b in zip(residual_maps,writes):x=a@x+b
    return x

def original_hc(state,theta,alpha,bias,eps=1e-6):
    n=accumulator(state)
    n=n*(n.square().mean(-1,keepdim=True)+eps).rsqrt()
    return alpha*(theta@n.mT).tanh()+bias

def best_block(n,d,L):
    if min(n,d,L)<1:raise ValueError("Positive dimensions required")
    cost=lambda k:n*d*((L+k-1)//k)+(n+2)*d*k
    k=min(range(1,L+1),key=cost)
    return k,cost(k),math.sqrt(n*L/(n+2))
