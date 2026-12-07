import torch
from Papers.DeepCrossAttention.pytorch.dca_classes import *
def test_collective_rank_and_diagonal_fit():
    torch.manual_seed(24);d=11
    D=torch.randn(3,d,d,dtype=torch.double)
    a=torch.randn(3,d,1,dtype=D.dtype)@torch.randn(3,1,d,dtype=D.dtype)
    p,q=perturbation_product(D,a)
    assert torch.linalg.matrix_rank(p-q,atol=1e-10)==3
    torch.testing.assert_close(p,(D[2]+a[2])@(D[1]+a[1])@(D[0]+a[0]))
    u=torch.randn(d,dtype=D.dtype);err,best,cost=diagonal_fit(p-q,u)
    torch.testing.assert_close(err,best+cost)
