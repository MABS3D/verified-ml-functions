import torch
from Papers.OPD2.pytorch.opd2 import *
def test_sign_and_frozen_teachers():
    s=torch.tensor([[-2.,0.,2.]],requires_grad=True).log_softmax(-1);t=torch.tensor([[3.,0.,-1.]],requires_grad=True).log_softmax(-1)
    torch.testing.assert_close(advantages(s,t,t),torch.zeros_like(s))
    a=advantages(s,t,s);torch.testing.assert_close((s.exp()*a).sum(-1),torch.zeros(1),atol=1e-6,rtol=0)
    assert not a.requires_grad and a[0,0]>0
