import torch
from Papers.ResFormer.pytorch.resformer import *
def test_paper_and_spec():
    v,f=torch.randn(2,2,4,3,5,dtype=torch.double)
    m=ValueResidual(4,True).double(); assert m(v,None) is v
    with torch.no_grad():m.a.copy_(torch.arange(4).reshape(1,-1,1,1)/3)
    y=m(v,f);p=torch.randn(2,4,3,3,dtype=v.dtype).softmax(-1)
    torch.testing.assert_close(p@y,m(p@v,p@f))
    y.sum().backward();torch.testing.assert_close(m.a.grad,(f-v).sum((0,2,3),keepdim=True))
    t=ValueResidual().double();torch.testing.assert_close(t(v,f),.5*(f+v))
    torch.testing.assert_close(dense([f,v],torch.tensor([.4,.6],dtype=v.dtype)),.4*f+.6*v)
    torch.testing.assert_close(plus_weights(torch.zeros(4),4),torch.ones(4))
