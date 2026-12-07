import torch
from Papers.Hyperloop.pytorch.hyperloop import Hyperloop,calibration_hessian

def test_gates_and_shared_grad():
    torch.manual_seed(12)
    m=Hyperloop(torch.nn.Linear(8,8),3,8).double()
    x=torch.randn(2,7,8,dtype=torch.double)
    s=x[...,None,:].repeat(1,1,3,1)
    for i,b in enumerate(m.boundaries):
        z=s.flatten(-2);z=z/(z.square().mean(-1,keepdim=True)+b.eps).sqrt()
        l=(z@b.proj.weight.T).unflatten(-1,(3,3))*b.alpha+b.bias
        p,w,r=l.sigmoid().unbind(-2)
        v=m.core((s*p[...,None]).sum(-2))+b.embedding
        s=s*r[...,None]+2*w[...,None]*v.unsqueeze(-2)
        torch.testing.assert_close(m(x,i+1),s.mean(-2))
    m(x,3).sum().backward()
    assert m.core.weight.grad.isfinite().all() and all(b.embedding.grad is not None for b in m.boundaries)
    flat=x.flatten(0,-2)
    torch.testing.assert_close(calibration_hessian([x,x]),4*flat.T@flat)
