import torch,pytest
from Papers.NorMuon.pytorch.normuon import *
@pytest.mark.parametrize("shape",[(3,7),(7,3)])
def test_against_svd_polynomial(shape):
    torch.manual_seed(7);m=torch.randn(*shape,dtype=torch.double)
    u,s,v=torch.linalg.svd(m,full_matrices=False);s=s/m.norm()
    for _ in range(5):s=3.4445*s-4.775*s**3+2.0315*s**5
    torch.testing.assert_close(ns5(m),(u*s)@v,atol=2e-12,rtol=2e-12)
def test_step_rms_and_zero():
    w=torch.nn.Parameter(torch.zeros(5,2));o=NorMuon([w],lr=.1,weight_decay=0)
    w.grad=torch.zeros_like(w);o.step();assert torch.count_nonzero(w)==0
    w.grad=torch.randn_like(w);o.step();torch.testing.assert_close(w.square().mean().sqrt(),torch.tensor(.02))
    assert o.state[w]["row"].shape==(5,1)
