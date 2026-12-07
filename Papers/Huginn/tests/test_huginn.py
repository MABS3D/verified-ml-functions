import torch
from Papers.Huginn.pytorch.huginn import Huginn,sample_depth,cache_slot

def test_forward_truncation():
    m=Huginn(17,8,torch.nn.Linear(8,8),torch.nn.Linear(8,8),torch.nn.Identity()).double()
    s=torch.zeros(1,4,8,dtype=torch.double,requires_grad=True);ids=torch.arange(4).view(1,-1)
    x=m(ids,5,2,s)
    torch.testing.assert_close(x,m(ids,5,5,s))
    x.sum().backward()
    assert s.grad is None and m.pre.weight.grad.abs().max()>0 and m.core.weight.grad.abs().max()>0
    assert cache_slot(16,16)==0
    a=torch.Generator().manual_seed(7);b=torch.Generator().manual_seed(7)
    assert [sample_depth(4,.4,a) for _ in range(10)]==[sample_depth(4,.4,b) for _ in range(10)]
