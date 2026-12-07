import torch,pytest
from Papers.ALM.pytorch.alm import *
def test_byte_chunks_and_bernoulli():
    t=[b"c",b"af",bytes([195,168])];s=[b"ca",b"f",bytes([195]),bytes([168])]
    z=align(t,s);assert z==[(0,2,0,2),(2,3,2,4)]
    lt=torch.tensor([.5,.4,.6],dtype=torch.double).log();ls=torch.tensor([.4,.5,.75,.8],dtype=torch.double).log().requires_grad_()
    x,y=chunk_logs(lt,ls,z);l=binary_loss(x,y);torch.testing.assert_close(l,torch.zeros_like(l))
    l.backward();assert ls.grad.abs().max()<1e-10
    q=torch.tensor([.25],dtype=torch.double);p=torch.tensor([.6],dtype=torch.double)
    torch.testing.assert_close(binary_loss(p.log(),q.log()),torch.distributions.kl_divergence(torch.distributions.Bernoulli(p),torch.distributions.Bernoulli(q)).sum())
    with pytest.raises(ValueError):align([b"x"],[b"y"])
def test_debias():
    t=torch.tensor([-.2,-.4]);s=t.clone();a,b=chunk_logs(t,s,[(0,1,0,1),(1,2,1,2)],torch.tensor([.2,.9]),torch.tensor([.5,.7]),.5)
    assert a.numel()==1;torch.testing.assert_close(a,t[1:]+torch.tensor(.9).log())
