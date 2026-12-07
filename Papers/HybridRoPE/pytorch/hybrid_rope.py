"""RNoPE-SWA v2, physical layers zero-based, local/local/local/global."""
import torch
def uses_rope(layer):return layer%4!=3
def rotary(x,positions,base=10000.):
    d=x.size(-1)
    if d%2:raise ValueError("Rotary width must be even")
    dtype=torch.float64 if x.dtype==torch.float64 else torch.float32
    freq=base**(-torch.arange(0,d,2,device=x.device,dtype=dtype)/d)
    phi=positions[...,None].to(dtype)*freq
    if phi.ndim==3:phi=phi[:,None]
    pairs=x.to(dtype).unflatten(-1,(d//2,2))
    a,b=pairs.unbind(-1);c,s=phi.cos(),phi.sin()
    return torch.stack((a*c-b*s,a*s+b*c),-1).flatten(-2).to(x.dtype)
def visible(layer,qpos,kpos,window=4096):
    gap=qpos[..., :,None]-kpos[...,None,:]
    return (gap>=0)&((gap<window) if uses_rope(layer) else True)
def qk(layer,q,k,positions,base=10000):
    return (rotary(q,positions,base),rotary(k,positions,base)) if uses_rope(layer) else (q,k)
