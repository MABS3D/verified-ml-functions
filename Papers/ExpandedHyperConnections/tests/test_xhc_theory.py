import torch
from Papers.ExpandedHyperConnections.pytorch.xhc_theory import fused_projections,flash_augmentation
def test_projection_and_flash_augmentation_value_and_jacobian():
    from torch.nn import functional as F
    torch.manual_seed(7)
    a=torch.randn(2,3,12,dtype=torch.double,requires_grad=True)
    r=torch.randn(4,12,dtype=a.dtype);w=torch.randn(3,12,dtype=a.dtype)
    z,p=fused_projections(a,r,w)
    e=F.layer_norm(a,(12,),eps=1e-6)@r.T;f=F.rms_norm(a,(12,),eps=1e-6)@w.T
    torch.testing.assert_close(z,e);torch.testing.assert_close(p,f)
    torch.testing.assert_close(torch.autograd.grad(z.square().sum()+p.square().sum(),a)[0],torch.autograd.grad(e.square().sum()+f.square().sum(),a)[0])
    h=torch.randn(2,3,4,dtype=a.dtype);p=torch.rand_like(h)
    W=torch.randn(2,3,4,5,dtype=a.dtype);o=torch.randn(2,3,5,7,dtype=a.dtype)
    torch.testing.assert_close(flash_augmentation(h,p,W,o),((h*p)[...,None]*(W@o)).sum(-2))
