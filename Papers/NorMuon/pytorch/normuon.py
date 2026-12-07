"""NorMuon, Algorithm 1. Single GPU. FP32 master moments, BF16 GEMMs on Ampere."""
import math
import torch

def ns5(m,steps=5,coeffs=(3.4445,-4.775,2.0315),fast=True):
    if m.ndim!=2:raise ValueError("Orthogonalization requires a matrix")
    # Transposing tall matrices computes the same singular-value polynomial.
    t=m.shape[0]>m.shape[1]; x=m.T if t else m
    x=x/x.norm().clamp_min(torch.finfo(x.dtype).tiny)
    if fast and x.is_cuda and torch.cuda.get_device_capability(x.device)[0]>=8 and x.dtype!=torch.float64:x=x.bfloat16()
    a,b,c=coeffs
    for _ in range(steps):
        g=x@x.T; x=a*x+(b*g+c*(g@g))@x
    return (x.T if t else x).to(m.dtype)
def row_update(o,v,beta,eps):
    v.mul_(beta).add_(o.square().mean(1,keepdim=True),alpha=1-beta)
    z=o/(v.sqrt()+eps)
    return z*(.2*math.sqrt(z.numel())/z.norm().clamp_min(eps))
class NorMuon(torch.optim.Optimizer):
    def __init__(self,params,lr=4e-4,betas=(.95,.95),eps=1e-8,weight_decay=.1,fast=True):
        if not (lr>=0 and eps>0 and all(0<=b<1 for b in betas)):raise ValueError("Invalid optimizer configuration")
        super().__init__(params,dict(lr=lr,betas=betas,eps=eps,weight_decay=weight_decay,fast=fast))
    @torch.no_grad()
    def step(self,closure=None):
        with torch.enable_grad():loss=None if closure is None else closure()
        for g in self.param_groups:
            a,b=g["betas"]
            for w in g["params"]:
                if w.grad is None:continue
                if w.ndim!=2 or w.grad.is_sparse:raise ValueError("Dense hidden matrices only")
                s=self.state[w];dtype=torch.float64 if w.dtype==torch.float64 else torch.float32
                if not s:s.update(momentum=torch.zeros_like(w,dtype=dtype),row=torch.zeros((w.size(0),1),device=w.device,dtype=dtype))
                m=s["momentum"];m.lerp_(w.grad.to(dtype),1-a)
                z=row_update(ns5(m,fast=g["fast"]),s["row"],b,g["eps"])
                w.mul_(1-g["lr"]*g["weight_decay"]).add_(z.to(w.dtype),alpha=-g["lr"])
        return loss
def distributed_owners(shapes,world_size):
    order=sorted(range(len(shapes)),key=lambda i:math.prod(shapes[i]),reverse=True)
    return {i:j%world_size for j,i in enumerate(order)}
