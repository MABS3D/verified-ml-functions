import pytest
import torch
from Papers.AnytimePretraining.pytorch.anytime_projection import averaged_modes
from Papers.AnytimePretraining.pytorch.anytime_gaussian import exact
from Papers.AnytimePretraining.pytorch.anytime_theory import averaged_risk

devices=["cpu"]+(["cuda"] if torch.cuda.is_available() else [])

@pytest.mark.parametrize("device",devices)
@pytest.mark.parametrize("s,n",[(0,1),(0,3),(1,3),(2,1)])
def test_with_direct_cross_covariances_and_all_gradients(device,s,n):
    t=lambda x:torch.tensor(x,device=device,dtype=torch.double,requires_grad=True)
    l,m,r,v=t([.12,.37,.09]),t([.1,.4,.21]),t([.11,.07,.09]),t(.65)
    a=averaged_modes(l,m,r,v,s,n)
    b=exact(l.sqrt().diag(),m.sqrt(),r,v,s,n)
    torch.testing.assert_close(a,.5*l*b["averaged_second"].diagonal(),atol=2e-14,rtol=3e-13)
    def derivatives(result):
        xs=(l,m,r,v)
        grads=torch.autograd.grad(result,xs,allow_unused=True,retain_graph=True)
        return [torch.zeros_like(x) if g is None else g for x,g in zip(xs,grads)]
    for x,y in zip(derivatives(a.sum()),derivatives(b["excess"])):
        torch.testing.assert_close(x,y,atol=2e-13,rtol=2e-12)

@pytest.mark.parametrize("device",devices)
def test_projection_increases_to_dominated_risk(device):
    prev=None
    for d in (1,4,16,128,1024):
        k=torch.arange(1,d+1,device=device,dtype=torch.double)
        l=k.pow(-1.5);m=k.pow(-.75)
        rates=.1*torch.arange(1,9,device=device,dtype=l.dtype).pow(-1/3)
        v=l.new_tensor(2.)
        result=averaged_modes(l,m,rates,v,4,5)
        if prev is not None:assert (result[:prev.numel()]+2e-14>=prev).all()
        prev=result
        torch.testing.assert_close(result.sum(),averaged_risk(l,m.sqrt(),rates,2.,4,5))
