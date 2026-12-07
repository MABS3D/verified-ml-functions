import pytest,torch
from Papers.DeepCrossAttention.pytorch.dca_base import base_factors

@pytest.mark.parametrize("caps,n", [([0],0),([2,4,0],0),([3],2),([2,4,3],2),([4,4],4)])
def test_base_class(caps,n):
    g=torch.Generator().manual_seed(765)
    M=torch.randn(4,n,generator=g,dtype=torch.double)@torch.randn(n,4,generator=g,dtype=torch.double)
    factors=base_factors(M,caps,1e-12);acc=torch.eye(4,dtype=M.dtype)
    for p,r in zip(factors,caps):
        assert torch.linalg.matrix_rank(p,atol=1e-12)<=r
        acc=acc@p
    torch.testing.assert_close(acc,M)
    if n:
        with pytest.raises(ValueError):base_factors(M,[n-1],1e-12)

@pytest.mark.parametrize("diag",[False,True])
def test_gated_classes(diag):
    from Papers.DeepCrossAttention.pytorch.dca_base import gated_factors,gated_read
    g=torch.Generator().manual_seed(415)
    M=torch.randn(5,3,generator=g,dtype=torch.double)@torch.randn(3,5,generator=g,dtype=torch.double)
    ranks=[1,0,2];parts=gated_factors(M,ranks,1e-12)
    off=torch.randn(5 if diag else (),generator=g,dtype=torch.double)
    x=torch.randn(2,7,5,generator=g,dtype=torch.double,requires_grad=True)
    ref=x@M.T+off*x;v=gated_read(x,parts,off);torch.testing.assert_close(v,ref)
    up=torch.randn(v.shape,generator=g,dtype=v.dtype)
    torch.testing.assert_close(torch.autograd.grad(v,x,up)[0],torch.autograd.grad(ref,x,up)[0])
    for p,r in zip(parts,ranks):assert torch.linalg.matrix_rank(p,atol=1e-12)<=r
