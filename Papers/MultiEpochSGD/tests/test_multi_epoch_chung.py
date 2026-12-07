import pytest
import torch
from Papers.MultiEpochSGD.pytorch.multi_epoch_chung import bounds
@pytest.mark.parametrize("b,alpha,beta,k",[(.1,.25,.25,1),(.1,.25,.25,300),(.7,.5,.75,257),(2.,1.5,2.,5),(3.,.1,4.,1300)])
def test_chung(b,alpha,beta,k):
    initial=.4;A=.7
    exact,strong,printed,coarse=bounds(b,alpha,beta,A,initial,k)
    s=b+torch.arange(1,k+1,dtype=torch.float64)
    tail=torch.cat(((1/s)[1:].flip((0,)).cumsum(0).flip((0,)),torch.zeros(1,dtype=s.dtype)))
    independent=initial*torch.exp(-alpha*(1/s).sum())+(A/s.pow(beta+1)*torch.exp(-alpha*tail)).sum()
    torch.testing.assert_close(exact,independent,rtol=3e-13,atol=2e-14)
    assert exact<=strong<=printed
    if coarse is None:assert alpha==beta
    else:assert printed<=coarse
