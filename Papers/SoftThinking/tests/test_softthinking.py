import torch
from Papers.SoftThinking.pytorch.softthinking import *
def test_barycenter_and_reset():
    z=torch.tensor([[0.,0.,0.]]);e=torch.randn(3,5);torch.testing.assert_close(concept(z,e),e.mean(0,keepdim=True))
    z[0,0]=20.;torch.testing.assert_close(concept(z,e,1),e[:1])
    n,stop=cold_step(z,torch.tensor([2]),.1,3);assert stop and int(n)==3
    assert int(cold_step(torch.zeros_like(z),n,.1,3)[0])==0
    assert abs(pass_at(4,1,2)-.5)<1e-8
