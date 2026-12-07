import torch
def rms_jvp(a,v,gain,eps):
    """Directional derivative for scalar or featurewise gain, including the radial direction."""
    den=a.square().sum(-1,True)+a.shape[-1]*eps
    if (den<=0).any():raise ValueError("RMSNorm derivative is undefined at this singularity")
    radial=v-a*((a*v).sum(-1,True)/den)
    return gain*torch.rsqrt(den/a.shape[-1])*radial
def sharp_bound(a,gain,eps):
    return gain.abs().amax()*torch.rsqrt(a.square().mean(-1)+eps)
def affine_branch(x,w1,b1,w2,b2):return torch.relu(x@w1+b1)@w2+b2
