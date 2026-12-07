import math
import torch
from Papers.MultiEpochSGD.pytorch.multi_epoch_spectral import probabilities,power_law_bounds,gaussian_fluctuation,integral_kernel_bounds
from Papers.MultiEpochSGD.pytorch.multi_epoch_exact import categorical_risk

def test_j4_d1_gaussian_and_bounded():
    for eta in (.02,.1,1.):
        e=torch.tensor(eta,dtype=torch.double,requires_grad=True);value=gaussian_fluctuation(e)
        torch.testing.assert_close(value,2*e.square())
        torch.testing.assert_close(torch.autograd.grad(value,e)[0],4*e)
        A=torch.tensor([1.,1.-eta],dtype=torch.double)
        assert abs(float(A.var(correction=0))-eta**2/4)<1e-14
        assert A.var(correction=0)>math.log(1)

def test_pointwise_survival_and_best_stable_step():
    u=torch.tensor([0.,.07,.6,1.],dtype=torch.double);p=torch.tensor([.1,.55,.3,.05],dtype=torch.double)
    for k in (0,1,6,40):
        for n in (1,9,400):
            q,lower,upper=probabilities(p,u,2*k,n)
            assert torch.all(q>=lower-1e-14) and torch.all(q<=upper+1e-14)
            exact=categorical_risk(p,u,1.,k,n)
            torch.testing.assert_close(exact,(p*u*q).sum()/2)
            assert exact<=categorical_risk(p,u,.87,k,n)+1e-15

def test_J7_and_categorical_sandwich_in_both_regimes():
    for scale in (.8,1.2,3.8):
        for m in (3,17,51):
            a,p=1.6,2.4
            X=(1+scale)*m**a
            low,actual,up=integral_kernel_bounds(a,p,X,m,4*m)
            assert low<=actual<=up
    for k in (1,7,10000):
        for n in (100,1500,10000):
            v=power_law_bounds(512,k,n,1.6,.7,.9)
            assert 0<v["lower"]<=v["risk"]<=v["upper"]
