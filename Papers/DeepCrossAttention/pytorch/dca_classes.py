"""Numerical witnesses for DCA Theorems 4.1 and 4.2."""
import torch
def perturbation_product(base,delta):
    if base.ndim!=3 or base.shape!=delta.shape or base.size(-1)!=base.size(-2):raise ValueError("Square matrices per layer required")
    x=torch.eye(base.size(-1),device=base.device,dtype=base.dtype);y=x
    for d,a in zip(base,delta):x,y=(d+a)@x,d@y
    return x,y
def diagonal_fit(A,u):
    diag=A.diagonal();res=A-torch.diag_embed(u)
    best=A-torch.diag_embed(diag)
    return res.square().sum(),best.square().sum(),(diag-u).square().sum()
