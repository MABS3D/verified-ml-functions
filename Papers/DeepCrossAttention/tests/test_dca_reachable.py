import pytest,torch
from Papers.DeepCrossAttention.pytorch.dca import gaussian_risk
from Papers.DeepCrossAttention.pytorch.dca_risk import two_choices
from Papers.DeepCrossAttention.pytorch.dca_reachable import reachable_choices,construct,read

@pytest.mark.parametrize("r",[0,1,2,4])
def test_actual_shared_gate_witnesses(r):
    gen=torch.Generator().manual_seed(660+r);A=torch.randn(5,5,generator=gen,dtype=torch.double)
    one,two,best=reachable_choices(A,r);free=two_choices(A,r)
    for candidate,unrestricted in zip((one,two),free[:2]):
        D,M,w=(candidate[k] for k in ("D","M","w"));B=A-D-M
        assert (M.T@w).norm()<1e-12
        assert unrestricted["minimum"]<=candidate["risk"]+1e-11
        torch.testing.assert_close(candidate["risk"],gaussian_risk(B,w))
        parts,gates=construct(candidate,[r//2,0,r-r//2])
        x=torch.randn(23,5,dtype=M.dtype,generator=gen,requires_grad=True)
        actual=read(x,parts,gates);ref=x@(D+M).T+(x@w).relu()[:,None]*x
        torch.testing.assert_close(actual,ref)
        up=torch.randn(x.shape,dtype=x.dtype,generator=gen)
        torch.testing.assert_close(torch.autograd.grad(actual,x,up)[0],torch.autograd.grad(ref,x,up)[0])
    torch.testing.assert_close(best,torch.minimum(one["risk"],two["risk"]))

def test_rejects_counterexample_target():
    I=torch.eye(3,dtype=torch.double)
    with pytest.raises(ValueError):
        construct(dict(D=0*I,M=I[0].outer(I[1]),w=I[0]),[1])
