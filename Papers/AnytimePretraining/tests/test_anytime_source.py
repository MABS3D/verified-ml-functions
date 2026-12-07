import math
import pytest
import torch
from Papers.AnytimePretraining.pytorch.anytime_source import finite_terms,prefix,rate

devices=["cpu"]+(["cuda"] if torch.cuda.is_available() else [])
@pytest.mark.parametrize("device",devices)
@pytest.mark.parametrize("a,b,s,n",[(1.5,2.4,2048,32),(1.4,2.8,1024,16)])
def test_finite_source_terms_and_gradients(device,a,b,s,n):
    scalar=lambda x:torch.tensor(x,device=device,dtype=torch.double,requires_grad=True)
    j=torch.arange(1,65,device=device,dtype=torch.double)
    lam=(.13+.01*torch.sin(j)).mul(j.pow(-a))
    en=(.15+.01*torch.cos(j)).mul(j.pow(-b))
    e,v,t,low,high,B=[scalar(x) for x in (en.sum().item(),1.,1.,.12,.14,.16)]
    k=1
    args=(e,v,t,low,high,B,a,b,s,n,k)
    terms=finite_terms(*args)
    assert terms.shape==(4,) and (terms>=0).all()
    g=1-a/b
    def c(h):return 1/(1-2*g) if g<.5 else 1+math.log(h)
    h=s+n
    hd=4*c(s)/s+h*(2*h/s)**2/n**2
    tl=t.square()*c(h)*h**(1-2*g)
    # Independent finite sum with the exact cutoff and the two unconditional envelopes.
    cut=t*lam*s**(1-g)>=math.log(n)
    assert cut[:k].all()
    var=torch.minimum(lam.square()*tl,torch.full_like(lam,hd))
    tighter=(en*torch.where(cut,en.new_tensor(1/n),en.new_tensor(1.))+7*v*var).sum()/2
    assert tighter<=terms.sum()
    terms.sum().backward()
    assert abs(e.grad.item()-.5/n)<1e-14
    assert abs(t.grad.item()-2*terms[3].item()/t.item())<2e-12
    assert abs(B.grad.item()-terms[2].item()/B.item())<2e-12
    # The lower capacity coefficient selects admissible k, without entering the bound at fixed k.
    assert low.grad is None
    with pytest.raises(ValueError,match="prefisso"):
        finite_terms(*args[:-1],10000)

def test_integer_prefix_and_common_log_factor():
    for a,b in [(1.4,2.8),(1.5,2.4),(2.,2.05)]:
        for n in [10**6,10**12,10**24]:
            k=prefix(b,n);x=n**(1/b)/math.log(n)
            assert x/2<=k<=x
            assert k**a*math.log(n)<=n**(a/b)
            assert rate(a,b,n)==pytest.approx(math.exp((1/b-1)*math.log(n)+2*a*math.log(math.log(n))))
