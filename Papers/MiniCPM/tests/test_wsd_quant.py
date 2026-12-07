import torch,pytest
from Papers.MiniCPM.pytorch.wsd_quant import *
def test_signed_grid_half_ties_constants_and_packing():
    w=torch.tensor([[-2.,-1.,-.5,13.,2.,2.,2.,2.]],dtype=torch.double)
    q=quantize(w,4);assert q.codes.tolist()==[[-8,-7,-6,7,-8,-8,-8,-8]]
    torch.testing.assert_close(unpack(q.packed(),8),q.codes)
    assert ((w-q.dequant()).abs()<=q.scale.repeat_interleave(4,1)/2+1e-14).all()
def test_hessian_correction_is_quadratic_minimum():
    g=torch.Generator().manual_seed(74)
    x=torch.randn(5,13,generator=g,dtype=torch.double)
    h=2*x@x.T;k=torch.linalg.inv(h);q=2;change=-.47
    d=change*k[:,q]/k[q,q]
    assert abs(d[q]-change)<1e-14
    for _ in range(10):
        v=torch.randn(5,generator=g,dtype=torch.double);v[q]=0
        torch.testing.assert_close((d+v)@h@(d+v)-d@h@d,v@h@v)
    w=torch.randn(3,5,generator=g,dtype=torch.double);q=quantize(w,5,x)
    assert q.packed().shape==(3,3) and torch.equal(unpack(q.packed(),5),q.codes)
    torch.testing.assert_close(quantize(w,5,torch.eye(5,dtype=w.dtype)).dequant(),quantize(w,5).dequant())
    with pytest.raises(torch.linalg.LinAlgError):quantize(w,5,torch.zeros_like(x))
    assert torch.isfinite(quantize(w,5,torch.zeros_like(x),damping=.01).dequant()).all()
