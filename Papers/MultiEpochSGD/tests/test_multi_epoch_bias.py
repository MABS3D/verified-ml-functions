import itertools
import pytest
import torch
from Papers.MultiEpochSGD.pytorch.multi_epoch_bias import one_pass

devs=["cpu"]+(["cuda"] if torch.cuda.is_available() else [])

@pytest.mark.parametrize("device",devs)
@pytest.mark.parametrize("n",[1,4,7])
def test_onepass_bias_direct_updates(device,n):
    t=lambda v:torch.tensor(v,device=device,dtype=torch.double,requires_grad=True)
    X=t([[1.,.2],[.4,.9]]);p=t([.4,.6]);u=t([-.7,.45]);eta=t(.2)
    r=one_pass(X,p,u,eta,n)
    words=torch.tensor(list(itertools.product(range(2),repeat=n)),device=device)
    weights=p[words].prod(-1);e=u.expand(len(words),-1)
    for j in range(n):
        row=X[words[:,j]];e=e-eta*(row*e).sum(1,keepdim=True)*row
    cov=X.T@(p[:,None]*X);risk=(weights*((e@cov)*e).sum(-1)).sum()/2
    torch.testing.assert_close(risk,r['actual'],atol=2e-14,rtol=3e-13)
    for a,b in zip(torch.autograd.grad(risk,(u,eta,X),retain_graph=True),torch.autograd.grad(r['actual'],(u,eta,X))):
        torch.testing.assert_close(a,b,rtol=2e-12,atol=4e-13)
    assert 0<r['actual']-r['proxy']<r['bound']

@pytest.mark.parametrize("device",devs)
def test_onepass_extreme_step(device):
    mk=lambda z:torch.tensor(z,device=device,dtype=torch.double)
    r=one_pass(mk([[0.],[1.]]),mk([.5,.5]),mk([-1.]),mk(1.),9)
    assert r['beta'].item()==.5
    torch.testing.assert_close(r['actual'],mk(.25*.5**9),atol=1e-16,rtol=1e-14)
    torch.testing.assert_close(r['proxy'],mk(.25*.25**9),atol=1e-16,rtol=1e-14)
    assert r['actual']-r['proxy']<=r['bound']

@pytest.mark.parametrize("device",devs)
def test_variance_relative_shrinking_steps(device):
    mk=lambda z:torch.tensor(z,device=device,dtype=torch.double)
    # Dimension one, X in {0,1}. Evaluate the true and surrogate geometric series stably at long horizons.
    gaps=[]
    for n in (32,512,8192,131072):
        eta=mk(1.7*n**-.85)
        raw_fail=eta-eta.square()/2
        surrogate_fail=eta-eta.square()/4
        geom=lambda fail: -torch.expm1(n*torch.log1p(-fail))/fail
        true=eta.square()/8*geom(raw_fail);proxy=eta.square()/8*geom(surrogate_fail)
        gaps.append(float((true/proxy-1).cpu()))
    assert all(a>b>0 for a,b in zip(gaps,gaps[1:]))
