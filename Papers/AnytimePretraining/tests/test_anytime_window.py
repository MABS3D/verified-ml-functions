import math
import pytest
import torch
from Papers.AnytimePretraining.pytorch.anytime_window import window_envelope,theorem_one,power_tail
from Papers.AnytimePretraining.pytorch.anytime_theory import averaged_risk

@pytest.mark.parametrize("first,count",[(0,1),(0,5),(2,5),(9,2)])
def test_off_diagonal_window_against_direct_risk(first,count):
    dtype=torch.double;l=torch.tensor([.8,.07,0.],dtype=dtype)
    w=torch.tensor([.23,-.6,2.1],dtype=dtype);h=first+count
    rates=torch.linspace(.2,.07,h,dtype=dtype)
    b,v=window_envelope(l,w.square(),rates,1.,first,count)
    risk=averaged_risk(l,w,rates,1.,first,count)
    assert 0<=risk<=b.sum()+v.sum()+4e-15
    a=1-rates[:,None]*l
    for i,lambda_i in enumerate(l):
        impulse=lambda j,t: float(torch.prod(a[j:t,i])) if j<=t else 0.
        mass=lambda j:sum(impulse(j,t) for t in range(first,h))/count
        assert b[i].item()==pytest.approx(.5*lambda_i*w[i]**2*mass(0)**2,abs=1e-14)
        assert v[i].item()==pytest.approx(3.5*sum((lambda_i*rates[p]*mass(p+1))**2 for p in range(h)),abs=1e-14)
    if first==count-1==0:assert v.sum()==0

@pytest.mark.parametrize("gamma",[.01,.22,.49,.5])
def test_spectral_rate_including_head_tail(gamma):
    l=torch.tensor([1.,.04,.001,0.],dtype=torch.double);m=l.flip((0,))*.1
    v=theorem_one(l,m,.45,gamma,1024,1.)
    assert v["head"].any() and not v["head"].all()
    assert torch.all(v["bias"]<=v["bias_bound"]+1e-12)
    assert torch.all(v["variance"]<=v["variance_bound"]+1e-12)

def test_power_tail_uses_remainder_to_infinity():
    for k in (1,5,39):
        for p in (1.01,1.6,2.25,4.):
            upto=20000
            s=torch.arange(k+1,upto+1,dtype=torch.double).pow(-p).sum().item()
            lower=(upto+1)**(1-p)/(p-1)
            assert s+lower<=power_tail(k,p)*(1+1e-14)

def test_capacity_head_and_unique_source_balance():
    from Papers.AnytimePretraining.pytorch.anytime_window import power_head,balanced_exponent
    for a,b in [(1.1,1.3),(2.,4.),(2.,2.01)]:
        g=1-a/b
        for N in (3,17,100,1000000):
            k=power_head(.8,a,.4,g,N)
            is_head=lambda j:.4*.8*j**(-a)*N**(1-g)>=math.log(N)
            assert (k==0 or is_head(k)) and not is_head(k+1)
        assert balanced_exponent(a,b,g)==pytest.approx(1-1/b)
        assert all(balanced_exponent(a,b,g+d)<balanced_exponent(a,b,g) for d in (-.001,.001))
