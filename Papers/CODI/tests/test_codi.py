import torch
from Papers.CODI.pytorch.codi import *
def test_stopgrad_and_decomposition():
    t=torch.randn(3,2,4,requires_grad=True);s=torch.randn_like(t,requires_grad=True)
    distill(t,s).backward();assert t.grad is None and s.grad.abs().sum()>0
    v,k=torch.randn(2,7,3);q=torch.randn(3)
    torch.testing.assert_close(reason_term(v,k,q),reason_term(v[:3],k[:3],q)+reason_term(v[3:],k[3:],q))
