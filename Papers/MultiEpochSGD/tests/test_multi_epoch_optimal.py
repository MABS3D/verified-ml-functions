import torch
import pytest
from Papers.MultiEpochSGD.pytorch.multi_epoch_optimal import normalized_spectral,transfer_grid,sublevel_bounds

def test_g4_correct_multiplicity_and_zero_projection():
    lam=torch.tensor([1.,1.,1.5,2.],dtype=torch.double)
    weight=lam*torch.tensor([1.,4.,9.,1.],dtype=torch.double)
    for t,bound in ((10000,.05),(1000000,.006),(100000000,.0006)):
        v=normalized_spectral(lam,weight,t**(-.75),t)
        assert abs(float(v)-5)<bound
    w=torch.tensor([0.,0.,1.,0.],dtype=torch.double)
    assert 0<normalized_spectral(lam,w,.015,200)<.1

def test_g10_moving_minimum_requires_uniformity():
    eps=.07
    proxy=torch.tensor([1.,1.01,2.],dtype=torch.double)
    R=proxy*torch.tensor([1.06,.94,1.],dtype=torch.double)
    rel,upper=transfer_grid(R,proxy,eps)
    assert 1<rel<=upper
    with pytest.raises(ValueError):transfer_grid(torch.tensor([1.,.01,2.]),proxy,eps)

def test_k4_real_gradient_exceeds_printed_coefficient():
    for noise in (-.01,0.,.01):
        x=torch.tensor([[1.]],dtype=torch.double);w=torch.zeros(1,dtype=torch.double,requires_grad=True)
        y=torch.tensor([1.+noise],dtype=torch.double);grad=torch.autograd.grad(((x@w-y).square()/2).sum(),w)[0].norm()
        g,c,p=sublevel_bounds(x,torch.ones_like(w),y-1,w.detach())
        torch.testing.assert_close(g,grad)
        assert p<grad<=c
    x=torch.tensor([[.3,.7],[.7,1.2],[-1.2,.9]],dtype=torch.double)
    truth=torch.tensor([.9,-1.1],dtype=torch.double);noise=torch.tensor([.1,-.03,.22],dtype=torch.double)
    for frac in [0.,.2,.9,1.]:
        w=frac*torch.linalg.lstsq(x,x@truth+noise).solution
        g,c,_=sublevel_bounds(x,truth,noise,w)
        assert g<=c
