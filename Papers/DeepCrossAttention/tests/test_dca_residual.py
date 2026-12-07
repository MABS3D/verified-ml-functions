import pytest,torch
from Papers.DeepCrossAttention.pytorch.dca_residual import residual_factors

@pytest.mark.parametrize("kind",["identity","projection","oblique","rotation","nilpotent","nonnormal","rank3"])
def test_residual_constructor(kind):
    eye=torch.eye(5,dtype=torch.double)
    gen=torch.Generator().manual_seed(118)
    A=eye.clone();P=torch.randn(5,5,dtype=torch.double,generator=gen)+3*eye
    if kind in ["projection","oblique"]:
        A[0,0]=A[1,1]=0
        if kind=="oblique":A=torch.linalg.solve(P,A@P)
    if kind=="rotation":A[:2,:2]=A.new_tensor([[0.,-1.],[1.,0.]])
    if kind=="nilpotent":A[:2,:2]=A.new_tensor([[0.,1.],[0.,0.]])
    if kind=="nonnormal":A[0,1]=4;A[1,2]=3
    if kind=="rank3":A+=torch.randn(5,3,dtype=A.dtype,generator=gen)@torch.randn(3,5,dtype=A.dtype,generator=gen)
    budget=[1,0,2];got=residual_factors(A,budget,atol=1e-10)
    Z=eye
    for f,r in zip(got,budget,strict=True):
        assert torch.linalg.matrix_rank(f-eye,atol=1e-9)<=r
        Z=Z@f
    torch.testing.assert_close(Z,A,rtol=1e-9,atol=1e-10)
    if kind!="identity":
        with pytest.raises(ValueError):residual_factors(A,[0],atol=1e-10)
