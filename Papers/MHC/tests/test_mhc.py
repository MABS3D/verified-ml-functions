import torch
from Papers.MHC.pytorch.mhc import MHC,sinkhorn,best_block,unroll

def test_column_then_row():
    torch.manual_seed(4)
    a=torch.randn(2,4,4,dtype=torch.double)
    m=a.exp()
    for _ in range(20):m=m/m.sum(-2,keepdim=True);m=m/m.sum(-1,keepdim=True)
    q=sinkhorn(a)
    torch.testing.assert_close(q,m)
    torch.testing.assert_close(q.sum(-1),torch.ones_like(q.sum(-1)))
    assert (q.sum(-2)-1).abs().max()<1e-7
    assert torch.linalg.matrix_norm(q,ord=2).max()<1.000001

def test_full_gradient():
    torch.manual_seed(1)
    x=torch.randn(2,3,4,8,dtype=torch.double,requires_grad=True)
    m=MHC(4,8).double()
    with torch.no_grad():m.phi.normal_();m.alpha.fill_(.3)
    y=m(x,torch.sin); p,w,r=m.maps(x)
    torch.testing.assert_close(y,r@x+w[...,None]*((p[...,None]*x).sum(-2).sin().unsqueeze(-2)))
    y.square().sum().backward()
    assert x.grad.isfinite().all() and m.phi.grad.isfinite().all()
    assert best_block(4,8,24)[:2]==(4,384)
    I=torch.eye(3);s=torch.randn(3,5)
    torch.testing.assert_close(unroll(s,[I,2*I],[s,s]),5*s)
