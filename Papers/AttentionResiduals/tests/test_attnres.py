import torch
import pytest
from Papers.AttentionResiduals.pytorch.attnres import AttnRes, block_forward,costs,hc_weight

@pytest.mark.parametrize("size",[1,2,4,9])
def test_two_phase_and_grads(size):
    torch.manual_seed(26)
    sites=[AttnRes(6).double() for _ in range(6)]
    for s in sites:
        with torch.no_grad():s.query.normal_();s.gain.normal_()
    x=torch.randn(2,3,6,dtype=torch.double,requires_grad=True)
    ops=[torch.sin,torch.tanh,torch.cos,torch.sigmoid,torch.sin]
    args=(x,sites[:-1],ops,sites[-1],size)
    a,b=block_forward(*args),block_forward(*args,two_phase=True)
    torch.testing.assert_close(a,b)
    params=[x]+[p for s in sites for p in s.parameters()]
    for da,db in zip(torch.autograd.grad(a.sum(),params),torch.autograd.grad(b.sum(),params)):
        torch.testing.assert_close(da,db)
    if size==1:
        bank=[x]
        for s,f in zip(sites,ops):bank.append(f(s(bank)))
        torch.testing.assert_close(a,sites[-1](bank))

def test_accounting():
    t=costs(4,2,1,1,8,16)
    assert (t["naive"],t["cached"],t["full_io_per_layer"])==(28,22,24)
    assert t["full_reads"]+t["full_writes"]==128*24
    a=torch.tensor([1.,2.]);b=torch.tensor([2.,-1.])
    A=torch.tensor([[0.,2.],[1.,0.]]);B=torch.diag(torch.tensor([3.,2.]))
    torch.testing.assert_close(hc_weight(b,a,[A,B]),b@A@B@a)
