"""MiniCPM v3 Appendix D. Grouped signed-int4 reference. Optional GPTQ Hessian calibration."""
from dataclasses import dataclass
import torch

@dataclass
class Quant4:
    codes:torch.Tensor
    scale:torch.Tensor
    zero:torch.Tensor
    group:int
    def dequant(self):
        return (self.scale[...,None]*(self.codes.reshape(*self.scale.shape,self.group).to(self.scale.dtype)-self.zero[...,None])).reshape_as(self.codes)
    def packed(self):
        """Two signed two's-complement nibbles per byte, first code in the low nibble."""
        x=self.codes.to(torch.uint8)&15
        if x.shape[-1]%2:x=torch.nn.functional.pad(x,(0,1))
        return x[...,::2]|(x[...,1::2]<<4)

def unpack(packed,width):
    x=torch.stack((packed&15,packed>>4),-1).flatten(-2)[...,:width].to(torch.int8)
    return torch.where(x>=8,x-16,x)

def affine_grid(w,group):
    if w.ndim!=2 or group<1 or w.shape[1]%group:raise ValueError("Group size must divide the input width")
    v=w.reshape(w.size(0),-1,group);lo=v.amin(-1);hi=v.amax(-1);scale=(hi-lo)/15
    # The paper leaves a zero-width interval undefined. A unit grid reconstructs the constant.
    scale=torch.where(scale>0,scale,torch.ones_like(scale));return scale,-lo/scale-8

def nearest(w,scale,zero):return (w/scale+zero+.5).floor().clamp(-8,7).to(torch.int8)

@torch.no_grad()
def quantize(w,group,calibration=None,damping=0.):
    """X is [input width, samples]. Positive damping is an explicit regularized variant."""
    if not w.is_floating_point() or not torch.isfinite(w).all():raise ValueError("Finite floating weight matrix required")
    x=w.to(torch.float64 if w.dtype==torch.float64 else torch.float32);scale,zero=affine_grid(x,group)
    if calibration is None:
        c=nearest(x.reshape(*scale.shape,group),scale[...,None],zero[...,None]).reshape_as(x)
        return Quant4(c,scale,zero,group)
    if calibration.ndim!=2 or calibration.shape[0]!=x.shape[1] or damping<0:raise ValueError("Invalid calibration matrix or damping")
    X=calibration.to(x);H=2*(X@X.T)
    if damping:H=H+damping*torch.eye(len(H),device=x.device,dtype=x.dtype)
    work=x.clone();c=torch.empty_like(x,dtype=torch.int8)
    for i in range(x.shape[1]):
        L=torch.linalg.cholesky(H[i:,i:])
        e=torch.zeros((len(L),1),dtype=x.dtype,device=x.device);e[0]=1
        col=torch.cholesky_solve(e,L)[:,0];s,z=scale[:,i//group],zero[:,i//group]
        c[:,i]=nearest(work[:,i],s,z);target=s*(c[:,i].to(x.dtype)-z)
        step=(target-work[:,i])/col[0];work[:,i:]+=step[:,None]*col[None,:]
    return Quant4(c,scale,zero,group)
