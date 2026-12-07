"""Zhang et al., xHC and Flash reference schedules, arXiv:2607.14530v1."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from Papers.Engram.pytorch.engram import accumulator,pack_segments,_lag
from Papers.MHC.pytorch.mhc import sinkhorn

def unitrms(x,eps):
    z=accumulator(x)
    return z*(z.square().mean(-1,keepdim=True)+eps).rsqrt()

def aug(out,kernels,docs=None):
    raw=accumulator(out);vs=[raw]
    runs=pack_segments(docs) if docs is not None else None
    for ker in kernels:
        g=torch.zeros_like(raw)
        for t,coef in enumerate(ker):
            a=_lag(raw,t)
            if runs is not None and t:a=torch.where((runs==_lag(runs,t,-1))[...,None],a,0.)
            g=g+a*coef
        v=g
        for prior in vs:
            den=prior.square().sum(-1,keepdim=True)
            v=v-((g*prior).sum(-1,keepdim=True)/torch.where(den>0,den,torch.ones_like(den)))*prior
        vs.append(v)
    return torch.stack(vs,-2)

class XHC(nn.Module):
    def __init__(self,d,n=16,k=4,fixed=2,kernels=(4,8,12),eps=1e-6):
        super().__init__()
        if not 0<=fixed<=k<=n or min(k,d)<1:raise ValueError("Invalid active set")
        self.n,self.k,self.m,self.eps=n,k,fixed,eps
        self.kr=1+len(kernels)
        self.router=nn.Linear(n*d,n,bias=False)
        self.pre=nn.Linear(n*d,n,bias=False)
        self.local=nn.Linear(k*d,k*k+k*self.kr,bias=False)
        self.alpha=nn.Parameter(torch.full((3,),.01))
        self.bp=nn.Parameter(torch.zeros(n))
        self.br=nn.Parameter(3*torch.eye(k))
        self.bw=nn.Parameter(torch.zeros(k,self.kr))
        self.kernels=nn.ParameterList(nn.Parameter(torch.randn(w,d)/math.sqrt(w)) for w in kernels)
    def premap(self,s):
        x=s.flatten(-2)
        return (self.pre(unitrms(x,self.eps).to(x.dtype))*self.alpha[0]+self.bp).sigmoid()
    def choose(self,s):
        x=s.flatten(-2)
        p=self.router(F.layer_norm(accumulator(x),(x.shape[-1],),eps=self.eps).to(x.dtype)).sigmoid()
        always=torch.arange(self.m,device=x.device).expand(*x.shape[:-1],self.m)
        ix=p[...,self.m:].argsort(dim=-1,descending=True,stable=True)[...,:self.k-self.m]+self.m
        return torch.cat((always,ix),-1),torch.cat((torch.ones_like(p[...,:self.m]),p.gather(-1,ix)),-1)
    def active_write(self,a,probs,out,docs=None,mix=True,features=None):
        z=self.local(unitrms(a.flatten(-2),self.eps).to(a.dtype))
        u,v=z.split([self.k**2,self.k*self.kr],-1)
        w=2*(v.unflatten(-1,(self.k,self.kr))*self.alpha[2]+self.bw).sigmoid()
        if mix:
            r=sinkhorn(u.unflatten(-1,(self.k,self.k))*self.alpha[1]+self.br)
            r=r/r.sum(-1,keepdim=True).clamp_min(1.)
            base=r@a.to(r.dtype)
        else:base=a
        if features is None:features=aug(out,self.kernels,docs)
        write=probs[...,None]*(w.to(features.dtype)@features)
        return (base+write).to(a.dtype)
    def forward(self,s,layer,docs=None):
        ids,p=self.choose(s)
        ix=ids[...,None].expand(*ids.shape,s.size(-1))
        out=layer((s*self.premap(s)[...,None]).sum(-2).to(s.dtype))
        return s.scatter(-2,ix,self.active_write(s.gather(-2,ix),p,out,docs))
    def forward_token(self,s,layer,old=None):
        ids,p=self.choose(s);ix=ids[...,None].expand(*ids.shape,s.size(-1))
        out=layer((s*self.premap(s)[...,None]).sum(-2).to(s.dtype))
        hist=out if old is None else torch.cat((old,out),1)
        feat=aug(hist,self.kernels)[:,-1:];tail=max((len(w)-1 for w in self.kernels),default=0)
        return s.scatter(-2,ix,self.active_write(s.gather(-2,ix),p,out,features=feat)),hist[:,-tail:].clone() if tail else hist[:,:0]
    def forward_registers(self,s,layer,docs,reg):
        ids,p=self.choose(s);ix=ids[...,None].expand(*ids.shape,s.size(-1))
        out=layer((s*self.premap(s)[...,None]).sum(-2).to(s.dtype))
        real=aug(out[:,~reg],self.kernels,None if docs is None else docs[:,~reg])
        feats=out.new_zeros((*out.shape[:-1],self.kr,out.size(-1)),dtype=real.dtype)
        feats[:,~reg]=real
        feats[:,reg,0,:]=out[:,reg].to(feats.dtype)
        return s.scatter(-2,ix,self.active_write(s.gather(-2,ix),p,out,features=feats))

def flash_window(s,sites,layers,docs=None):
    """Equations 17–19 and 28–38. Works over two/four sublayers, fixed entry router."""
    if len(sites) not in (2,4) or len(sites)!=len(layers):raise ValueError("Flash uses 2/4 sublayers")
    ids,p=sites[0].choose(s)
    ix=ids[...,None].expand(*ids.shape,s.size(-1))
    initial=s.gather(-2,ix); active=initial
    for i,(site,f) in enumerate(zip(sites,layers)):
        pre=site.premap(s)
        base=(pre[...,None]*s).sum(-2)
        dx=(pre.gather(-1,ids)[...,None]*(active-initial)).sum(-2)
        out=f((base+dx).to(s.dtype))
        active=site.active_write(active,p,out,docs,mix=i==len(sites)-1)
    return s.scatter(-2,ix,active)

def overhead(n,k,C,kernels,layers):
    kr=1+len(kernels)
    px=(4*n*n+2*k**3+k*k+k*k*kr+sum(kernels))*C
    pm=(4*n*n+2*n**3)*C
    return (px,pm,6*px*layers,6*pm*layers)
