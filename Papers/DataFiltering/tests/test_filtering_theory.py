import math,torch,pytest
from Papers.DataFiltering.pytorch.filtering_theory import *
def test_weighted_kl_and_crossover():
    w=torch.tensor([.1,.2,.3,.4],dtype=torch.double);lab=torch.tensor([1,1,0,0]);keep=torch.tensor([1.,.5,0.,.4],dtype=torch.double,requires_grad=True)
    p,q,g=filter_gain(w,lab,keep,1);torch.testing.assert_close(g,q.log()-p.log());g.backward();assert keep.grad[0]>0>keep.grad[2]
    assert measured_crossover([80,20,40],[[1.,.2],[1.3,1.],[.6,.5]],[[.8,.5]])==80
    assert measured_crossover([40],[[.5]],[[.5]]) is None
def test_low_rank_optimum_matches_direct_population_on_singular_covariance():
    p=torch.tensor([.4,.6],dtype=torch.double);cov=torch.zeros(2,4,4,dtype=torch.double)
    cov[0,0,0]=2;cov[1,2,2]=.7
    u=torch.tensor([[1.,.3],[.4,1.2]],dtype=torch.double)
    v=torch.tensor([[.8,13.,12.,9.],[-5.,-7.,1.4,3.]],dtype=torch.double)
    for r in range(3):
        m,lower,sv=orthogonal_rank_fit(p,cov,u,v,r,.04)
        err=.04+sum(pi*((ui[:,None]*vi[None,:]-m)@ci*(ui[:,None]*vi[None,:]-m)).sum() for pi,ci,ui,vi in zip(p,cov,u,v))
        torch.testing.assert_close(err,lower);assert torch.linalg.matrix_rank(m)<=r
    cov[1,0,0]=1.
    with pytest.raises(ValueError):orthogonal_rank_fit(p,cov,u,v,1)
