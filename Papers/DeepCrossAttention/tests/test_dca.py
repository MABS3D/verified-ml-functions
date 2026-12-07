import numpy as np
import pytest
import torch
from Papers.DeepCrossAttention.pytorch.dca import GRN,DeepCrossAttention,history,b6,b7,bounds,gaussian_risk

@pytest.mark.parametrize("version",[1,2,3])
def test_raw_history(version):
    s=torch.randn(2,7,3,6,dtype=torch.double)
    m=GRN(6,3,version).double()
    torch.testing.assert_close(m(s),s.sum(-2))
    with torch.no_grad():
        m.b.normal_()
        if m.w is not None:m.w.normal_()
    ref=sum((m.b[i]+(torch.relu((s[...,i,:]*m.w).sum(-1,keepdim=True)) if m.w is not None else 0))*s[...,i,:] for i in range(3))
    torch.testing.assert_close(m(s),ref)

def test_separate_projections():
    m=DeepCrossAttention(3,4)
    assert len({p.w.data_ptr() for p in m.branches})==3
    x=torch.randn(1,2,3)
    s=history(x,[x*2,x*3,x*4,x*5],2)
    torch.testing.assert_close(s,torch.stack([5*x,4*x,5*x,x],-2))
    torch.testing.assert_close(m(s,lambda q,k,v:q+k+v),3*s.sum(-2))

def test_exact_moment_witness():
    # Deterministic Gauss–Hermite quadrature. By Gaussian symmetry positive half
    # of the fourth moment is exactly half the integral of a degree-four polynomial.
    z,p=np.polynomial.hermite.hermgauss(12)
    z=z*2**.5;p=p/np.sqrt(np.pi)
    actual=(p*np.maximum(z,0)**2*z**2).sum()
    assert actual==pytest.approx(1.5,abs=1e-12)
    assert b6(1,1,published=True)==1. and b6(1,1)==pytest.approx(actual)
    a=torch.tensor([[2.]],dtype=torch.double)
    zero=torch.zeros(1,dtype=torch.double)
    assert gaussian_risk(a,zero)==4
    torch.testing.assert_close(b7(zero),zero.reshape(1,1))
    result=bounds(torch.diag(torch.tensor([3.,2.,1.])),1)
    assert result["residual"]==1 and result["grn2"]==0

def test_decoder_skips():
    from Papers.DeepCrossAttention.pytorch.dca import DCADecoder
    class Att(torch.nn.Module):
        def forward(self,q,k,v):return q+2*k+3*v
    m=DCADecoder(4,3,Att(),torch.nn.Identity()).double()
    s=torch.randn(1,5,3,4,dtype=torch.double)
    q=s.sum(-2)
    a=m.norms[0](q)+2*m.norms[1](q)+3*m.norms[2](q)
    torch.testing.assert_close(m(s),a+m.norms[3](a+q))
