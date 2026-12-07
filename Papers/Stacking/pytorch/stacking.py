import copy,math,torch
from torch import nn
def stack(layers,times):return nn.ModuleList(copy.deepcopy(layer) for _ in range(times) for layer in layers)
def direct(w,rows,cols):
    ri=torch.arange(rows,device=w.device)%w.size(0);ci=torch.arange(cols,device=w.device)%w.size(1)
    return w[ri[:,None],ci]/ci.bincount(minlength=w.size(1))[ci]
def zero(w,rows,cols):
    if rows<w.size(0) or cols<w.size(1):raise ValueError("Growth only")
    v=torch.randn(rows,cols,device=w.device,dtype=w.dtype)/cols**.5
    v[:w.size(0),:w.size(1)]=w;v[w.size(0):,:w.size(1)]=0;return v
def learned(w,left,right):return left@w@right
def depth_mix(weights,depth):return torch.einsum("jl,l...->j...",depth,weights)
def growth_fit(n,compute,what="d"):
    a,b,c=(.88,163.27,-5.74) if what=="d" else (1.01,-29.88,-7.36)
    return 10**(a*math.log10(n)+b/math.log10(compute)+c)
def speedup(scratch,grown):return scratch/grown-1
