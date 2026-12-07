import pytest
import torch
from Papers.MHAR.pytorch.mhar import MHAR, delta, replacement, equivalent_compute

@pytest.mark.parametrize("heads",[1,2,4])
def test_read_and_grad(heads):
    torch.manual_seed(8)
    d=8
    m=MHAR(d,heads).double()
    with torch.no_grad(): m.query.normal_(); m.gain.uniform_(.3,1.4)
    x=torch.randn(2,3,5,d,dtype=torch.double,requires_grad=True)
    # Scalar head, full-width RMS, normalizing across sources.
    k=x*(x.square().mean(-1,keepdim=True)+m.eps).rsqrt()*m.gain
    y=[]
    for h in range(heads):
        sl=slice(h*(d//heads),(h+1)*(d//heads))
        alpha=(k[...,sl]@m.query[h]).softmax(-1)
        y.append((alpha[...,None]*x[...,sl]).sum(-2))
    ref=torch.cat(y,-1); out=m(x)
    torch.testing.assert_close(out,ref)
    torch.testing.assert_close(m.online(x),ref)
    up=torch.randn_like(out)
    ref_grads=torch.autograd.grad(ref,(x,m.query,m.gain),up)
    for a,b in zip(m.vjp(x,up),ref_grads):torch.testing.assert_close(a,b,rtol=1e-10,atol=1e-10)
    assert m.query.numel()==d
    if heads==1: assert abs(m.disagreement(x).item())<1e-12
    else: assert m.disagreement(x)>0

def test_identities():
    m=MHAR(8,4)
    x=torch.randn(3,4,8)
    torch.testing.assert_close(m(x),x.mean(-2))
    torch.testing.assert_close(delta(x,0,x.flip([1])),x,rtol=0,atol=0)
    emb=x[:,0]
    torch.testing.assert_close(replacement(emb,[m],[lambda v:3*v],m),2*emb)
    assert equivalent_compute(2.,1.,.5)==4.

def test_delta_residual_identity_and_online():
    torch.manual_seed(17)
    m=MHAR(8,4,residual=True).double()
    x=torch.randn(2,3,7,8,dtype=torch.double,requires_grad=True)
    y=m(x)
    last=x[...,-1,:]
    rel=(y-last).norm()/last.norm()
    assert rel.item()<0.05
    torch.testing.assert_close(m.online(x),y)
    y.square().mean().backward()
    assert m.query.grad.abs().sum()>0 and m.gate.grad.abs().sum()>0
    with torch.no_grad(): m.gate.zero_()
    torch.testing.assert_close(m(x),last,rtol=0,atol=0)
    with pytest.raises(ValueError,match="residual=False"): m.vjp(x,torch.ones_like(y))
