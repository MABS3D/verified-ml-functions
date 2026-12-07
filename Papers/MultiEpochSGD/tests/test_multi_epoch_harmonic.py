import itertools
from fractions import Fraction as Q
import pytest
import torch
from Papers.MultiEpochSGD.pytorch.multi_epoch_harmonic import eigenvalues,grouped,last_risk,quadrature


@pytest.mark.parametrize('device',['cpu']+(['cuda'] if torch.cuda.is_available() else []))
def test_exact_continuous_risk_against_direct_sgd(device):
    lam=eigenvalues(2,device);x,z,p=quadrature(2,device)
    assert (torch.linalg.vector_norm(x,dim=1)<=1).all()
    assert torch.allclose((x.T*p)@x,lam.diag(),rtol=2e-15,atol=2e-16)
    assert torch.allclose((p[:,None]*x**4).sum(0),(15/7)*lam**2,rtol=2e-15,atol=2e-16)
    n=2;words=torch.tensor(list(itertools.product(range(len(z)),repeat=n)),device=device)
    start=lam.new_tensor([.23,-.71],requires_grad=True);gain=lam.new_tensor(.79,requires_grad=True)
    u=start.expand(len(words),-1)
    for t,idx in enumerate(words.T):
        row=x[idx]
        u=u-gain/(1+t*lam.min())*row*((u*row).sum(-1)-z[idx])[:,None]
    actual=((u.square()@lam)*p[words].prod(-1)).sum()/2
    expected=last_risk(lam,start,gain,n)
    assert torch.allclose(actual,expected,rtol=3e-14,atol=3e-16)
    a=torch.autograd.grad(actual,(start,gain));b=torch.autograd.grad(expected,(start,gain))
    for aa,bb in zip(a,b):
        assert torch.allclose(aa,bb,rtol=5e-14,atol=3e-16)


def test_grouped_against_exact_rationals():
    for d in (2,4,16):
        lo=Q(1,10*d);eig=[d*lo]+[lo]*(d-1);m=[Q(0)]*d
        for t in range(13):
            risk=sum(l*v for l,v in zip(eig,m))/2
            assert abs(float(risk)-grouped(d,t))<4e-16
            eta=1/(1+t*lo)
            m=[(1-2*eta*l)*v+eta**2*(2*l*risk+Q(8,7)*l*l*v+l) for l,v in zip(eig,m)]


def test_domains_and_zero_horizon():
    lam=eigenvalues(2);u=lam.new_tensor([.5,-.4]);one=lam.new_tensor(1.)
    assert last_risk(lam,u,one,0)==(lam@u.square())/2
    for d,n in ((1,4),(2,-1)):
        with pytest.raises(ValueError):
            grouped(d,n)
    with pytest.raises(ValueError):
        last_risk(lam,u,one*1.1,2)
