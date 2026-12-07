import torch
from Papers.SelectiveLatentThinking.pytorch.selective import *
def test_prefix_and_gate():
    assert int(accepted(torch.tensor([3.,2.,1.,7.]),1))==2
    b=torch.arange(6.).reshape(1,-1);assert reliable(b,b) and not reliable(b,-b)
    assert dual_update(.1,1,.5,torch.ones(2))==0
    z=torch.tensor([[-2.,4.]])
    assert torch.isclose(grpo(z,z,torch.tensor([1.]),torch.ones_like(z)),torch.tensor(0.))
    c=Compressor(4,3);x=torch.randn(2,3,4);assert c(x).shape==(2,1,4)
