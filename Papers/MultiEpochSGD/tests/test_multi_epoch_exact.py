from itertools import product
import torch
from Papers.MultiEpochSGD.pytorch.multi_epoch import sgd
from Papers.MultiEpochSGD.pytorch.multi_epoch_exact import categorical_risk, proxy, optimal_proxy_step
def test_i1_all_fresh_samples_shuffled_then_reused():
    p=torch.tensor([.23,.77],dtype=torch.float64);s=torch.tensor([.4,1.3],dtype=p.dtype)
    eta=.45;k=3;n=3;ident=torch.eye(2,dtype=p.dtype);ans=0.
    for sample in product(range(2),repeat=n):
        ix=torch.tensor(sample);x=(ident*s.sqrt())[ix]
        for prior in [(1.,1.),(-1.,1.),(1.,-1.),(-1.,-1.)]:
            target=p.new_tensor(prior);y=x@target
            w=sgd(x,y,[[2,1,0],[1,0,2],[0,2,1]],eta)
            ans+=p[ix].prod()/4 * ((w-target).square()*p*s).sum()/2
    torch.testing.assert_close(categorical_risk(p,s,eta,k,n),ans)
def test_g9_exact_minimum_and_printed_derivative():
    a=torch.tensor(1.,dtype=torch.float64);l=2*a;b=4*a;t=10*a
    eta=optimal_proxy_step(a,l,b,t).detach().requires_grad_()
    d=torch.autograd.grad(proxy(a,l,b,t,eta),eta)[0]
    torch.testing.assert_close(d,a*0)
    printed=(torch.log(4*a*l*t/b)/(2*l*t)).detach().requires_grad_()
    torch.testing.assert_close(torch.autograd.grad(proxy(a,l,b,t,printed),printed)[0],-a)
    assert proxy(a,l,b,t,eta) < proxy(a,l,b,t,printed)
def test_i1_zero_contraction_and_early_step():
    p=torch.ones(1,dtype=torch.float64);s=p.clone();eta=p.new_tensor(1.,requires_grad=True)
    r=categorical_risk(p,s,eta,2,1);assert r==0 and torch.autograd.grad(r,eta)[0]==0
    torch.testing.assert_close(categorical_risk(p,s,eta,0,3),p.sum()/2)
