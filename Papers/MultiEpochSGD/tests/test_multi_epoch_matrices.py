import itertools
import pytest
import torch
from Papers.MultiEpochSGD.pytorch.multi_epoch_matrices import fresh_moments,replay_moments,noiseless

devs=["cpu"]+(["cuda"] if torch.cuda.is_available() else [])
def setup(dev):
    f=lambda q:torch.tensor(q,device=dev,dtype=torch.double,requires_grad=True)
    return f([[1.,.4],[-.2,.7],[.3,.8]]),f([.25,.25,.5]),f(.37)

@pytest.mark.parametrize("device",devs)
@pytest.mark.parametrize("n",[0,1,4])
def test_iid_moments_direct(device,n):
    rows,p,eta=setup(device);f=fresh_moments(rows,p,eta,n)
    order=tuple(reversed(range(n)))
    exact=replay_moments(rows,p,eta,n,[order])
    torch.testing.assert_close(f['mean'],exact['mean'],atol=2e-14,rtol=2e-13)
    torch.testing.assert_close(f['error'],exact['error'],atol=2e-14,rtol=2e-13)
    assert f['error'].item()>=-1e-14 and f['error']<=n*f['single']+1e-14<=f['bound']+2e-14
    if n:
        for a,b in zip(torch.autograd.grad(f['error'],(rows,eta)),torch.autograd.grad(exact['error'],(rows,eta))):
            torch.testing.assert_close(a,b,rtol=5e-12,atol=2e-13)

@pytest.mark.parametrize("device",devs)
def test_dependent_suffixes_and_noncommutation(device):
    x,p,e=setup(device)
    r=replay_moments(x,p,e,3,[(2,0),(1,0,2),(0,1,2)])
    assert 0<r['error']<r['bound']
    assert float((r['target']-r['mean']).detach().abs().max())>.005
    with pytest.raises(ValueError):replay_moments(x,p,e,3,[(1,1)])
    with pytest.raises(ValueError):replay_moments(x,p,e,20,[])
    with pytest.raises(ValueError):fresh_moments(x,p,e*10,3)

@pytest.mark.parametrize("device",devs)
def test_noiseless_best_from_labels(device):
    for n,k,eta in [(0,2,1.),(4,3,.37),(4,1,1.),(4,5,1.)]:
        e=torch.tensor(eta,dtype=torch.double,device=device,requires_grad=True)
        data=e.new_tensor(list(itertools.product((0.,1.),repeat=n)))
        w=e.new_zeros(len(data)); order=tuple(range(n))
        for epoch in range(k):
            for j in (order if epoch%2==0 else order[::-1]): w=w-e*data[:,j]*(data[:,j]*w-data[:,j])
        actual=(w-1).square().mean()/4
        direct,opt=noiseless(e,k,n)
        torch.testing.assert_close(actual,direct,rtol=1e-13,atol=1e-14)
        assert direct>=opt and opt.item()==2.**(-n-2)
        if n: torch.testing.assert_close(torch.autograd.grad(direct,e)[0],torch.autograd.grad(actual,e)[0])
