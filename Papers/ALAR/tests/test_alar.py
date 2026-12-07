import torch
from Papers.ALAR.pytorch.alar import *
def test_rewards_and_masking():
    t=torch.tensor([True,False,True]);n=torch.tensor([2.,2.,0.]);turns=torch.tensor([2.,2.,0.])
    r=trajectory_rewards(t,n,turns,torch.tensor([True,True,False]),torch.ones(3),1)
    torch.testing.assert_close(r,torch.tensor([1.3,-.3,-1.]))
    p=torch.randn(1,4,requires_grad=True);action_loss(p,torch.tensor([[0,0,1,0]]).bool(),torch.tensor([[1,0,0,0]]).bool()).backward()
    assert p.grad.tolist()==[[-1.,0.,-1.,0.]]
