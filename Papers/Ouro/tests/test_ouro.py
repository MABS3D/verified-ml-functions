import math
import torch
from Papers.Ouro.pytorch.ouro import exit_mass,quantile_exit,stage1,stage2,reachability

def test_probability_and_freeze():
    z=torch.tensor([[-2.,4.,.2],[15.,-2.,1.]],requires_grad=True)
    p,_=exit_mass(z);torch.testing.assert_close(p.sum(-1),torch.ones(2))
    t=torch.rand(2,4,requires_grad=True)
    a=stage1(t,z)
    torch.testing.assert_close(stage1(t,z,prior=torch.full_like(t,.25))-a,torch.full_like(a,.05*math.log(4)))
    gates=torch.randn_like(t,requires_grad=True)
    stage2(t,gates).sum().backward()
    assert t.grad is None and gates.grad.isfinite().all() and (gates.grad[:,0]==0).all()
    assert (quantile_exit(p,0)==1).all()
    assert exit_mass(torch.empty(3,0))[0].equal(torch.ones(3,1))

def test_graph_construct():
    for n in (1,3,7,10):
        torch.manual_seed(n)
        h=torch.rand(n,n)<.12;c=torch.rand(n,n)<.1
        closure=h|c|torch.eye(n,dtype=torch.bool)
        for k in range(n):closure=closure|(closure[:,k,None]&closure[k,None,:])
        steps=1+math.ceil(math.log2(max(1,n-1)))
        assert torch.equal(reachability(h,c,steps),closure)
        assert torch.equal(reachability(h,c,steps+1),closure)
