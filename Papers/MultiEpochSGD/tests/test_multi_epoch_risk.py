import math
import pytest
import torch
from Papers.MultiEpochSGD.pytorch.multi_epoch_risk import bernoulli_risk,labelled_risk
devices=["cpu"]+(["cuda"] if torch.cuda.is_available() else [])

@pytest.mark.parametrize("device",devices)
@pytest.mark.parametrize("n,k",[(2,3),(3,2)])
def test_shuffled_label_risk(device,n,k):
    t=lambda z:torch.tensor(z,dtype=torch.double,device=device,requires_grad=True)
    x=t([[.8,-.25],[.5,.9]]);p=t([.45,.55]);u=t([-.72,.37]);e=t(.036);v=t(.6)
    r=labelled_risk(x,p,u,e,v,n,k)
    assert r['paths']==2**(2*n)*math.factorial(n)**k
    assert r['bound_valid'] and (r['actual_bias']-r['proxy_bias']).abs()<=r['bias_bound']
    total=r['actual_bias']+r['actual_variance']
    torch.testing.assert_close(r['actual'],total,rtol=3e-13,atol=2e-15)
    for a,b in zip(torch.autograd.grad(r['actual'],(e,x,u,v),retain_graph=True),torch.autograd.grad(total,(e,x,u,v))):
        torch.testing.assert_close(a,b,rtol=4e-12,atol=3e-14)

@pytest.mark.parametrize("device",devices)
def test_binomial_mixture_matches_all_labels_and_orders(device):
    mk=lambda z:torch.tensor(z,dtype=torch.double,device=device,requires_grad=True)
    p,e,v,u=map(mk,(.47,.31,.76,-1.23))
    r=bernoulli_risk(3,2,p,e,v,u)
    a=labelled_risk(mk([[0.],[1.]]),torch.stack([1-p,p]),u[None],e,v,3,2)
    for left,right in [('actual','actual'),('bias','actual_bias'),('variance','actual_variance'),('proxy','proxy')]:
        torch.testing.assert_close(r[left],a[right],atol=3e-15,rtol=2e-13)
    for g,b in zip(torch.autograd.grad(r['actual'],(p,e,v,u)),torch.autograd.grad(a['actual'],(p,e,v,u))):
        torch.testing.assert_close(g,b,rtol=2e-12,atol=2e-14)

@pytest.mark.parametrize("device",devices)
def test_growing_epochs_finite_risks(device):
    mk=lambda z:torch.tensor(z,dtype=torch.double,device=device)
    p,v,u=map(mk,(.47,.76,-1.23));gaps=[]
    for n in (64,512,4096,32768,131072):
        k=2+int(math.log2(n)//3);T=k*n;e=mk(math.log(T)/(2*p.item()*T))
        r=bernoulli_risk(n,k,p,e,v,u);gaps.append(abs((r['actual']/r['proxy']-1).item()))
    assert all(a>b>0 for a,b in zip(gaps,gaps[1:])) and gaps[-1]<.002
