"""xHC Eqs. 20–22 and 34. Reference tensors expose the two linear contractions."""
import torch
from Papers.Engram.pytorch.engram import accumulator
def fused_projections(x,router,pre,eps=1e-6):
    """Weights are output-by-input; concatenate to share the raw projection."""
    if router.shape[-1]!=x.shape[-1] or pre.shape[-1]!=x.shape[-1] or eps<=0:raise ValueError("Invalid projection")
    a=accumulator(x);r=router.to(a);w=pre.to(a)
    mu=a.mean(-1,keepdim=True);nu=a.square().mean(-1,keepdim=True)
    zr,zp=(a@torch.cat((r,w)).T).split([len(r),len(w)],dim=-1)
    vr=(nu-mu.square()).clamp_min(0)
    return (zr-mu*r.sum(-1))*(vr+eps).rsqrt(),zp*(nu+eps).rsqrt()
def flash_augmentation(pre,prob,post,basis):
    if pre.shape!=prob.shape or post.shape[-2]!=pre.shape[-1] or post.shape[-1]!=basis.shape[-2]:
        raise ValueError("Incompatible active-stream or augmentation axes")
    return torch.einsum("...k,...k,...kr,...rd->...d",pre,prob,post,basis)
