import pytest
import torch
from Papers.AnytimePretraining.pytorch.anytime_gaussian import exact,quadrature
from Papers.AnytimePretraining.pytorch.anytime_theory import averaged_risk

@pytest.mark.parametrize("device",["cpu"]+(["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("s,n",[(0,1),(0,3),(1,3),(2,2)])
def test_entire_coupled_trajectory_and_gradients(device,s,n):
    def t(v):return torch.tensor(v,dtype=torch.double,device=device,requires_grad=True)
    F,w,r,v=t([[.6,.25],[-.3,1.1]]),t([.9,-.4]),t([.1,.08,.04]),t(.7)
    a=exact(F,w,r,v,s,n);b=quadrature(F,w,r,v,s,n)
    for k in a:torch.testing.assert_close(a[k],b[k],rtol=6e-12,atol=2e-13)
    # Test all derivatives even when the risk window only contains the initial iterate.
    for result in (a,b):
        score=result['risk']+.019*result['cross'][-1,0].square().sum()+result['mean'][-1].sum()*.01
        result['grads']=torch.autograd.grad(score,(F,w,r,v))
    for g,h in zip(a['grads'],b['grads']):torch.testing.assert_close(g,h,rtol=2e-11,atol=5e-13)
    if n>1:
        H=F@F.T
        avg_risk=torch.stack([(torch.trace(H@b['cross'][i,i])+v)/2 for i in range(s,s+n)]).mean()
        assert a['risk']<avg_risk

def test_rotated_spectrum_singular_and_zero_noise():
    F=torch.tensor([[.3],[.4]],dtype=torch.double);w=torch.tensor([.1,-.8],dtype=torch.double)
    r=torch.tensor([.25,.1,.04],dtype=torch.double);z=torch.tensor(0.,dtype=torch.double)
    a=exact(F,w,r,z,1,3);b=quadrature(F,w,r,z,1,3)
    for k in a:torch.testing.assert_close(a[k],b[k],rtol=1e-12,atol=2e-14)
    l,Q=torch.linalg.eigh(F@F.T)
    torch.testing.assert_close(a['excess'],averaged_risk(l.clamp_min(0),Q.T@w,r,0.,1,3),rtol=2e-12,atol=2e-14)
    none=exact(F*0,w,r,z,0,4)
    assert none['risk']==0
    torch.testing.assert_close(none['mean'],w.expand(4,2))
