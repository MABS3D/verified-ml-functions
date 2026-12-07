import itertools
import math
import pytest
import torch
from Papers.MultiEpochSGD.pytorch.multi_epoch_variance import shuffled_variance

devs=["cpu"]+(["cuda"] if torch.cuda.is_available() else [])

@pytest.mark.parametrize("device",devs)
@pytest.mark.parametrize("n,k",[(1,1),(2,2),(3,2)])
def test_end_to_end_g2_permutations(device,n,k):
    t=lambda x:torch.tensor(x,device=device,dtype=torch.double,requires_grad=True)
    # Rotated covariance. All original labels and row identities survive every shuffle.
    atoms,p,e,v=t([[1.,.2],[-.4,.8]]),t([.35,.65]),t(.2),t(.7)
    r=shuffled_variance(atoms,p,e,v,n,k)
    assert r['paths']==2**n*math.factorial(n)**k
    torch.testing.assert_close(r['proxy_trajectory'],r['proxy'],atol=2e-14,rtol=3e-13)
    for a,b in zip(torch.autograd.grad(r['proxy_trajectory'],(atoms,e,v),retain_graph=True),
                   torch.autograd.grad(r['proxy'],(atoms,e,v),retain_graph=True)):
        torch.testing.assert_close(a,b,rtol=3e-12,atol=3e-13)
    assert abs(r['actual']-r['proxy'])<=r['bound']+1e-14
    if n==1 and k==1:torch.testing.assert_close(r['actual'],r['proxy'],rtol=2e-13,atol=1e-14)
    if n==2 and k==2:
        # Completely independent oracle using ordinary forward SGD and all persistent labels.
        cov=atoms.T@(p[:,None]*atoms);avg=e.new_zeros(())
        signs=list(itertools.product((-1.,1.),repeat=n));ps=list(itertools.permutations(range(n)))
        for js in itertools.product(range(len(atoms)),repeat=n):
            mass=p[list(js)].prod()/len(signs)/len(ps)**k;x=atoms[list(js)]
            for sh in itertools.product(ps,repeat=k):
                for sig in signs:
                    y=v.sqrt()*e.new_tensor(sig);w=atoms.new_zeros(atoms.shape[1])
                    for j in sum(sh,()):w=w-e*x[j]*(x[j]@w-y[j])
                    avg=avg+mass*(w@cov@w)/2
        torch.testing.assert_close(avg,r['actual'],atol=1e-14,rtol=3e-13)
        torch.testing.assert_close(torch.autograd.grad(avg,e)[0],torch.autograd.grad(r['actual'],e)[0])

@pytest.mark.parametrize("device",devs)
def test_g2_endpoints_and_d1(device):
    t=lambda v:torch.tensor(v,device=device,dtype=torch.double)
    r=shuffled_variance(t([[0.],[1.]]),t([.5,.5]),t(.5),t(1.),2,1)
    torch.testing.assert_close(r['actual']-r['proxy'],t(1/512),rtol=1e-14,atol=2e-16)
    r=shuffled_variance(t([[1.]]),t([1.]),t(1.),t(.8),2,3)
    torch.testing.assert_close(r['actual'],r['proxy'])
    with pytest.raises(ValueError):shuffled_variance(t([[1.]]),t([1.]),t(1.),t(1.),9,4)
