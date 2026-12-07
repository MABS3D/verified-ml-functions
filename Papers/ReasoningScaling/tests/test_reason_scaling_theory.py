import torch
from Papers.ReasoningScaling.pytorch.reason_scaling import sigmoid_curve,derivative_per_decade
from Papers.ReasoningScaling.pytorch.reason_scaling_theory import *
def test_paper_logistic_tangent():
    x=torch.tensor([14.,18.,21.],dtype=torch.double,requires_grad=True);lo,hi,mid,g=.1,.8,17.5,.9
    y=log_curve(x,lo,hi,mid,g);torch.testing.assert_close(y,sigmoid_curve(10.**x,lo,hi,10.**mid,g))
    der,=torch.autograd.grad(y.sum(),x);torch.testing.assert_close(der,derivative_per_decade(y,lo,hi,g))
    diff=local_line(x+1e-4,x,lo,hi,mid,g)-log_curve(x+1e-4,lo,hi,mid,g)
    assert diff.abs().max()<1e-8
