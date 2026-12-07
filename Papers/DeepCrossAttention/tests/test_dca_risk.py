import math,numpy as np,pytest,torch
from Papers.DeepCrossAttention.pytorch.dca import gaussian_risk
from Papers.DeepCrossAttention.pytorch.dca_risk import best_relu_witness,two_choices

def test_boundary_and_skew():
    for A in [-torch.eye(3,dtype=torch.double),torch.tensor([[0.,2.],[-2.,0.]],dtype=torch.double)]:
        sol=best_relu_witness(A)
        assert sol["radius"]==0 and sol["w"].abs().sum()==0
        torch.testing.assert_close(sol["minimum"],A.square().sum())

def test_1d_halfline_quadrature():
    node,weight=np.polynomial.legendre.leggauss(40)
    # Integrate each half-line up to 13 standard deviations independently.
    v=torch.tensor(np.r_[6.5*(node-1),6.5*(node+1)],dtype=torch.double)
    m=torch.tensor(np.tile(6.5*weight,2),dtype=torch.double)*(-v.square()/2).exp()/math.sqrt(2*math.pi)
    for b in [-1.4,0.,.9,2.1]:
        B=v.new_tensor([[b]]);s=best_relu_witness(B);w=s["w"][0]
        direct=(m*(b*v-(w*v).relu()*v).square()).sum()
        torch.testing.assert_close(s["minimum"],direct,rtol=3e-13,atol=3e-13)

@pytest.mark.parametrize("rank",[0,1,3])
def test_both_witnesses(rank):
    gen=torch.Generator().manual_seed(765)
    A=torch.randn(4,4,generator=gen,dtype=torch.double)
    one,two,best=two_choices(A,rank)
    for s in (one,two):
        torch.testing.assert_close(s["B"].trace(),A.new_zeros(()),atol=1e-13,rtol=0.)
        assert torch.linalg.matrix_rank(s["M"],atol=1e-12)<=rank
        assert torch.equal(s["D"],torch.diag(s["D"].diagonal()))
        val=gaussian_risk(A-s["D"]-s["M"],s["w"]);torch.testing.assert_close(val,s["minimum"])
        for _ in range(30):
            z=torch.randn(4,generator=gen,dtype=torch.double)
            assert gaussian_risk(s["B"],z)>=s["minimum"]-1e-12
    torch.testing.assert_close(best,torch.minimum(one["minimum"],two["minimum"]))
