import itertools
from fractions import Fraction as F
import pytest
import torch
from Papers.MultiEpochSGD.pytorch.multi_epoch_categorical import atoms,equivalent,risk


DEV=['cpu']+(['cuda'] if torch.cuda.is_available() else [])


@pytest.mark.parametrize('device',DEV)
@pytest.mark.parametrize('kind',['power','log'])
def test_against_sgd_on_every_dataset(device,kind):
    d,n,k=3,3,2
    p,L=atoms(kind,d,3.2,1.1,device)
    eta=(.63/L.max()).requires_grad_()
    # La loss è diagonale. Una componente del prior con segno ±1 ha lo stesso quadrato.
    teacher=p.new_tensor([-1.,1.,-1.]); X=L.sqrt().diag(); y=X@teacher
    words=torch.tensor(list(itertools.product(range(d),repeat=n)),device=device)
    inds=words[:,[0,1,2,2,0,1]];w=torch.zeros((len(words),d),device=device,dtype=p.dtype)
    for ids in inds.T:
        x=X[ids]; w=w-eta*x*((w*x).sum(-1)-y[ids])[:,None]
    exact=(p[words].prod(-1)*((w-teacher).square()*(p*L)).sum(-1)).sum()/2
    val=risk(p,L,eta,k,n)
    assert torch.allclose(exact,val,rtol=3e-13,atol=2e-15)
    assert torch.allclose(torch.autograd.grad(exact,eta)[0],torch.autograd.grad(val,eta)[0],rtol=4e-13,atol=2e-15)
    best=L.amax().reciprocal().requires_grad_()
    v=risk(p,L,best,k,n);der=torch.autograd.grad(v,best)[0]
    assert torch.isfinite(der) and der<=0 and v<=val
    rec=equivalent(p,L,k,n)
    assert 0<rec['first']<=k*n and rec['fresh_log']<=rec['target_log']<rec['previous_log']


@pytest.mark.parametrize('device',DEV)
def test_rational_crossing_and_degenerate_dimension(device):
    n,k=5,4
    L=[F(1,i) for i in range(1,5)];p=[x**2/sum(z**2 for z in L) for x in L]
    def true(K,N):
        return sum(x*z*(1-x*(1-(1-z)**(2*K)))**N for x,z in zip(p,L))/2
    target=true(k,n);m=next(i for i in range(k*n+1) if true(1,i)<=target)
    p_,L_=atoms('power',4,3.,1.,device);rec=equivalent(p_,L_,k,n)
    assert rec['first']==m and abs(rec['risk']-float(target))<2e-15
    p1,L1=atoms('log',1,2.,1.,device);rec=equivalent(p1,L1,4,7)
    assert rec['first']==1 and rec['risk']==0.
    assert risk(p1,L1,L1.amax().reciprocal(),3,0)==L1.sum()/2


def test_domains():
    with pytest.raises(ValueError):
        atoms('power',4,2.,1.)
    p,L=atoms('power',4,3.,1.)
    with pytest.raises(ValueError):
        risk(p,L,p.new_tensor(1.01),2,7)
