import torch,pytest
from Papers.MultiEpochSGD.pytorch.multi_epoch_theory import *
def test_spectral_against_matrix_products():
    torch.manual_seed(292);h=torch.randn(7,7,dtype=torch.double);h=(h@h.T)/20+torch.eye(7)/10
    e,U=torch.linalg.eigh(h);v=torch.randn(7,dtype=e.dtype);s,eta,k,n=.5,.03,3,7
    r=risk_terms(e,U.T@v,s,eta,k,n);I=torch.eye(7,dtype=e.dtype);q=I-eta*h
    a=q.matrix_power(n);z=q.matrix_power(n*k)
    oracle=torch.stack((.5*v@z@h@z@v,s/n*torch.linalg.solve(I+a,(I-z)@(a-z)).trace(),
                       eta*s/2*torch.linalg.solve(2*I-eta*h,h@(I-z@z)).trace()))
    torch.testing.assert_close(r,oracle);torch.testing.assert_close(mean_pair(h,eta,6,2),q.matrix_power(8)@h)
    assert risk_terms(e,U.T@v,s,eta,1,n)[1]==0 and (r>=0).all()
def test_two_different_spectra_same_eigenvalue_decay():
    for name in ("power","log"):
        p,a,h=categorical_spectrum(19,3.,.5,name);torch.testing.assert_close(p.sum(),p.new_tensor(1))
        i=torch.arange(1,20,dtype=p.dtype);torch.testing.assert_close(h/h[0],i.pow(-3))
        lr=lr_polynomial(i,2.,.5,.7);assert (lr[1:]<lr[:-1]).all()
        x,y,k,t=spectral_rates(4,10000,3.,.5,name);assert min(x,y,k,t)>0
    assert leading_terms(2,100,.5,1.5,.1,3)["low_reuse"]==2
