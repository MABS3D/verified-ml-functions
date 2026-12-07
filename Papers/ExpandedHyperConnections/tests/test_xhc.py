import torch
from Papers.ExpandedHyperConnections.pytorch.xhc import XHC,flash_window,aug

def test_full_flash_and_packing():
    torch.manual_seed(60)
    x=torch.randn(1,8,6,8,dtype=torch.double,requires_grad=True)
    att=XHC(8,6,3,1,()).double();mlp=XHC(8,6,3,1,(2,4)).double()
    docs=torch.tensor([[2]*4+[4]*4])
    ids,p=att.choose(x)
    assert (ids[...,0]==0).all() and (p[...,0]==1).all()
    ix=ids[...,None].expand(*ids.shape,8)
    y=att(x,torch.sin,docs)
    active_mask=torch.zeros_like(x).scatter(-2,ix,1).bool()
    assert torch.equal(y[~active_mask],x[~active_mask])
    explicit=x
    for i,(m,fn) in enumerate(zip([att,mlp],[torch.sin,torch.tanh])):
        out=fn((m.premap(x)[...,None]*explicit).sum(-2))
        explicit=explicit.scatter(-2,ix,m.active_write(explicit.gather(-2,ix),p,out,docs,mix=i==1))
    res=flash_window(x,[att,mlp],[torch.sin,torch.tanh],docs)
    torch.testing.assert_close(explicit,res)
    res.square().mean().backward()
    assert x.grad.isfinite().all() and att.router.weight.grad.isfinite().all()
    z=torch.randn(1,8,8,dtype=torch.double)
    a=aug(z,mlp.kernels,docs)
    torch.testing.assert_close(a[:,4:],aug(z[:,4:],mlp.kernels))
    g=a@a.mT
    assert (g-torch.diag_embed(g.diagonal(dim1=-2,dim2=-1))).abs().max()<1e-10
