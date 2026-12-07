import torch
from Papers.SelfDistilledRLVR.pytorch.rlsd import *
def test_direction_and_decomposition():
    a=torch.tensor([-1.,0.,1.]);t=torch.tensor([[3.,-4.]]*3,requires_grad=True);s=torch.zeros_like(t)
    h=credit(a,t,s);torch.testing.assert_close(h,torch.tensor([[-.8,-1.2],[0.,0.],[1.2,.8]]))
    assert not h.requires_grad
    t=torch.tensor([[.2,.8],[.9,.1]],dtype=torch.double);w=torch.tensor([.4,.6],dtype=t.dtype)
    all_,noise,model=kl_decomposition(t,w,w);torch.testing.assert_close(all_,noise+model)
    torch.testing.assert_close(telescoped(w),w[-1]/w[0])
