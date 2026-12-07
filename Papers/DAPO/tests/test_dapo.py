import torch
from Papers.DAPO.pytorch.dapo import *
def test_token_weighting_and_clip():
    r=torch.tensor([[1.,-1.],[1.,1.]]);assert groups(r>0).tolist()==[True,False]
    offsets=torch.tensor([[0.,0.,0.],[0.,0.,0.]],requires_grad=True);mask=torch.tensor([[1,0,0],[1,1,1]])
    l=objective(offsets,torch.zeros_like(offsets),torch.tensor([1.,-1.]),mask);assert float(l.detach())==.5
    l.backward();assert offsets.grad[0,1]==0
    torch.testing.assert_close(overlong(torch.tensor([2.,6.,8.,9.]),8,4),torch.tensor([0.,-.5,-1.,-1.]))


def test_asymmetric_clipping_on_both_sides():
    # A positive advantage clips high ratios. A negative one clips low ratios.
    ratios = torch.tensor([2.0, 0.4, 1.1, 0.9], dtype=torch.float64)
    logp = ratios.log().requires_grad_()
    adv = torch.tensor([1., -1., 1., -1.], dtype=logp.dtype)
    loss = objective(logp, torch.zeros_like(logp), adv, torch.ones_like(logp))
    expected_gains = logp.new_tensor([1.28, -0.8, 1.1, -0.9])
    torch.testing.assert_close(loss, -expected_gains.mean())
    gradient, = torch.autograd.grad(loss, logp)
    torch.testing.assert_close(gradient, logp.new_tensor([0., 0., -1.1, 0.9]) / 4)
