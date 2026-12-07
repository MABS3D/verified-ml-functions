import math
import pytest
import torch
from Papers.GatedAttention.pytorch.gated_attention import GatedAttention

@pytest.mark.parametrize("device",["cpu",pytest.param("cuda",marks=pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA"))])
def test_g1_explicit_heads(device):
    m=GatedAttention(16,4,2).to(device).double()
    x=torch.randn(2,7,16,device=device,dtype=torch.double,requires_grad=True)
    def heads(weight, count):
        return (x @ weight.T).reshape(2, 7, count, 4).transpose(1, 2)
    q, k, v = heads(m.q.weight, 4), heads(m.key.weight, 2), heads(m.value.weight, 2)
    g=m.gate.wg(x).sigmoid().reshape(2,7,4,4)
    rows=[]
    for i in range(7):
        heads=[]
        for h in range(4):
            scores=(q[:,h,i,None]*k[:,h//2,:i+1]).sum(-1)/2
            heads.append((scores.softmax(-1)[...,None]*v[:,h//2,:i+1]).sum(1)*g[:,i,h])
        rows.append(m.wo(torch.cat(heads,-1)))
    oracle=torch.stack(rows,1)
    y=m(x);torch.testing.assert_close(y,oracle)
    upstream = torch.randn_like(y)
    variables = [x, m.q.weight, m.key.weight, m.value.weight, m.gate.wg.weight, m.wo.weight]
    actual = torch.autograd.grad(y, variables, upstream)
    reference = torch.autograd.grad(oracle, variables, upstream)
    for got, expected in zip(actual, reference):
        torch.testing.assert_close(got, expected, rtol=1e-9, atol=1e-11)

def test_zero_gate_and_variants():
    x=torch.randn(1,5,16)
    a=GatedAttention(16,4,2);b=GatedAttention(16,4,2,"none")
    b.load_state_dict({k:v for k,v in a.state_dict().items() if not k.startswith("gate.")})
    with torch.no_grad():a.gate.wg.weight.zero_()
    torch.testing.assert_close(a(x),b(x)/2)
    for position in ("query","key","value","output"):
        assert GatedAttention(16,4,2,position,headwise=True,shared=True)(x).shape==x.shape
