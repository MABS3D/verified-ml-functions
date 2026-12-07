import torch
from Papers.HybridRoPE.pytorch.hybrid_rope import *
def test_relative_and_window():
    q,k=torch.randn(2,2,3,7,8,dtype=torch.double)
    p=torch.arange(7).repeat(2,1);a,b=qk(0,q,k,p)
    x,y=qk(0,q,k,p+101);torch.testing.assert_close(a@b.mT,x@y.mT)
    torch.testing.assert_close(a.norm(dim=-1),q.norm(dim=-1))
    assert qk(3,q,k,p)[0] is q
    assert visible(1,p,p,2)[0,5].tolist()==[False,False,False,False,True,True,False]
    assert visible(3,p,p,2)[0,5].tolist()==[True]*6+[False]
