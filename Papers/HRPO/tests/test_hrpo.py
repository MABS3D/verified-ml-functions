import torch
from Papers.HRPO.pytorch.hrpo import *
def test_hybrid_only_thinking():
    m=HybridGate(3);h=torch.randn(2,3);z=torch.randn(2,5);e=torch.randn(5,3)
    y=m(h,z,e,torch.tensor([True,False]));torch.testing.assert_close(y[1],h[1]);y.sum().backward()
    assert m.lam.grad.abs().sum()>0
    ac=(-m.c*torch.nn.functional.softplus(m.lam)).exp()
    assert (ac>=.9).all() and (ac<=.999).all()
