import torch
from Papers.LongToShort.pytorch.longshort import *
def test_hessian_diagonal_and_shift():
    w=torch.rand(3,requires_grad=True);d=torch.tensor([1.,2.,4.]);H=trace_hessian((d*w*w/2).sum(),w)
    torch.testing.assert_close(H,d.sum())
    s=torch.tensor([1.,2.,9.]);l=coefficients(s,torch.ones_like(s));u=(s-1)/8
    torch.testing.assert_close(l.mean(),.5+.15*(u.mean()-1))
