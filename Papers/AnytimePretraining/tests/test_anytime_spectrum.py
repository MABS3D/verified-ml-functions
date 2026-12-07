import torch,pytest
from Papers.AnytimePretraining.pytorch.anytime_spectrum import *
def test_countable_geometric_spectrum_truncations_and_unrolled_noise():
    r=.97;sigma=.5;rates=torch.tensor([.2,.43,.1,.4,.05],dtype=torch.double)
    l=(1-r)*r**torch.arange(2048,dtype=torch.double)
    init=torch.full_like(l,.3);b,v=exponential_envelope(l[:13],init[:13],rates,sigma,trace=1.,initial_energy=.3)
    m=init
    for t,eta in enumerate(rates,1):
        m=moment(l,m,eta,sigma);assert l@m<=2*.3+sigma
        assert (m[:13]<=b[t]+v[t]+1e-14).all()
        explicit=sum(7*sigma*x.square()*l[:13]*(-2*l[:13]*rates[j+1:t].sum()).exp() for j,x in enumerate(rates[:t]))
        torch.testing.assert_close(explicit,v[t],rtol=1e-12,atol=1e-14)
    with pytest.raises(ValueError):exponential_envelope(l[:3],init[:3],rates,0.)
def test_power_increments():
    j=torch.tensor([.1,1.,2.,2.,7.],dtype=torch.double);i=j+torch.tensor([1,0,9,230,8])
    for a in [.05,.4,.5]:
        lo,mid,hi=power_increment_bounds(i,j,a);assert ((lo<=mid+1e-12)&(mid<=hi+1e-12)).all()
