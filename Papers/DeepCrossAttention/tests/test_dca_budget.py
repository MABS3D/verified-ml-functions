import math
import pytest
import torch
from Papers.DeepCrossAttention.pytorch.dca_budget import params,rank_loss_bound,comparison,build
from Papers.DeepCrossAttention.pytorch.dca import gaussian_risk
from Papers.DeepCrossAttention.pytorch.dca_reachable import construct,read

def test_budgets_for_integer_architectures():
    counts=[0]*4
    for d in range(1,37):
        for m in range(1,d+1):
            for depth in range(1,m+1):
                for v in range(1,4):
                    p=params(v,d,m,depth);r,rem=divmod(p,2*d)
                    if rem or r>d:continue
                    counts[v]+=1
                    assert p==params(0,d,r,1)
                    assert 0<=r-m<=rank_loss_bound(v,d,r)+1e-12
    assert min(counts[1:])>100

@pytest.mark.parametrize("m,r",[(0,0),(0,3),(1,3),(3,4),(4,5),(2,5)])
def test_rotated_witness_matches_literal_network(m,r):
    gen=torch.Generator().manual_seed(765);dtype=torch.double;d=5
    U=torch.linalg.qr(torch.randn(d,d,dtype=dtype,generator=gen)).Q
    e=torch.tensor([15.,5.,4.,4.,.25],dtype=dtype)
    v=comparison(e,m,r);w=build(U,e,m);parts,gates=construct(w,[m//2,m-m//2])
    x=torch.randn(11,d,dtype=dtype,generator=gen,requires_grad=True)
    literal=read(x,parts,gates);B=w["A"]-w["M"]-w["D"]
    direct=x@(w["D"]+w["M"]).T+(x@w["w"]).relu().unsqueeze(1)*x
    torch.testing.assert_close(literal,direct)
    torch.testing.assert_close(w["M"].T@w["w"],torch.zeros(d,dtype=dtype),atol=2e-13,rtol=0.)
    torch.testing.assert_close(gaussian_risk(B,w["w"]),v["shared"])
    torch.testing.assert_close(torch.autograd.grad(literal.sum(),x)[0],torch.autograd.grad(direct.sum(),x)[0])
    assert v["gain_residual_scalar"]>=(d-m)*e[-1]**2-(r-m)*e[0]**2-1e-12
    if r>m:
        c=1/(math.pi*(d+2))
        assert v["gain_residual_shared"]>=(d-m-c)*e[-1]**2-(r-m-c/2)*e[0]**2-1e-12

def test_sufficient_threshold_degenerate_and_tied_spectra():
    for d in (1,2,5,11,25):
        for hi,lo in ((2.,0.),(1.,1.),(3.,1.),(10.,1.),(0.,0.)):
            e=torch.linspace(hi,lo,d,dtype=torch.double)
            for m in range(d):
                for r in range(m,d+1):
                    v=comparison(e,m,r)
                    if (r-m)/(d-m)<=float(v["eta2"]):
                        assert v["shared"]<=v["residual"]+1e-11
    v=comparison(torch.ones(7),4,7)
    assert v["residual"]==v["shared"]==0  # strict improvement is impossible here
