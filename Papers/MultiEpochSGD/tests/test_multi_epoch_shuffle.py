import pytest
import torch
from Papers.MultiEpochSGD.pytorch.multi_epoch_shuffle import geometric_risk,collision_gram,exhaustive_risk

@pytest.mark.parametrize('k,n',[(0,3),(1,3),(3,2),(3,3),(5,1)])
def test_exact_shuffle_noisy(k,n):
    f=lambda x:torch.tensor(x,dtype=torch.float64,requires_grad=True)
    l,theta,sigma2,eta=map(f,(1.7,-.9,1.3,.19))
    closed=geometric_risk(l,theta,sigma2,eta,k,n);raw=exhaustive_risk(l,theta,sigma2,eta,k,n)
    torch.testing.assert_close(closed.sum(),raw,rtol=1e-12,atol=1e-13)
    torch.testing.assert_close(collision_gram(l,theta,sigma2,eta,k,n),raw,rtol=1e-12,atol=1e-13)
    gc=torch.autograd.grad(closed.sum(),(l,theta,sigma2,eta),allow_unused=True)
    gr=torch.autograd.grad(raw,(l,theta,sigma2,eta),allow_unused=True)
    for a,b in zip(gc,gr):
        torch.testing.assert_close(a,b if b is not None else torch.zeros_like(a),rtol=1e-10,atol=2e-12)
    if k<=1:assert closed[1].item()==0
    else:assert closed[1].item()>0

def test_full_contraction_uses_last_label():
    l,theta,sigma2,eta=[torch.tensor(x,dtype=torch.float64) for x in (2.,8.,3.,.5)]
    torch.testing.assert_close(geometric_risk(l,theta,sigma2,eta,3,2).sum(),sigma2/2)
    torch.testing.assert_close(exhaustive_risk(l,theta,sigma2,eta,3,2),sigma2/2)
