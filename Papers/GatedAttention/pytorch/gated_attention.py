"""Qiu et al. G1 after SDPA, before Wo. Q,K,V are [B,heads,T,Dh]."""
import torch
from torch import nn
import torch.nn.functional as F

def sdpa(q,k,v,mask=None,causal=True):
    if mask is not None and causal:raise ValueError("Combine causal and document masks explicitly")
    return F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=causal,
                                         dropout_p=0.,enable_gqa=q.size(1)!=k.size(1))

class Gate(nn.Module):
    def __init__(self,d,heads,width,headwise=False,shared=False,mode="sigmoid",add=False):
        super().__init__()
        self.h=1 if shared else heads
        self.w=1 if headwise else width
        self.mode,self.add=mode,add
        self.wg=nn.Linear(d,self.h*self.w,bias=False)
    def forward(self,y,x):
        z=self.wg(x).unflatten(-1,(self.h,self.w)).transpose(1,2)
        if self.mode=="sigmoid":g=z.sigmoid()
        elif self.mode=="silu":g=F.silu(z)
        elif self.mode=="ns":g=.5+.5*z.sigmoid()
        elif self.mode=="identity":g=z
        else:raise ValueError("Unknown gate")
        return y+g if self.add else y*g

class GatedAttention(nn.Module):
    def __init__(self,d,qheads,kvheads,position="sdpa",**gate_options):
        super().__init__()
        if qheads%kvheads or d%qheads:raise ValueError("Invalid grouped-query attention shape")
        self.h,self.k,self.dh=qheads,kvheads,d//qheads
        self.q,self.key,self.value=(nn.Linear(d,h*self.dh,bias=False) for h in (qheads,kvheads,kvheads))
        self.wo=nn.Linear(d,d,bias=False)
        if position not in ("sdpa","query","key","value","output","none"):raise ValueError("Unknown location")
        self.position=position
        heads=kvheads if position in ("key","value") else (1 if position=="output" else qheads)
        self.gate=Gate(d,heads,d if position=="output" else self.dh,**gate_options) if position!="none" else None
    def project(self,x):
        q,k,v=[w(x).unflatten(-1,(h,self.dh)).transpose(1,2) for w,h in
               [(self.q,self.h),(self.key,self.k),(self.value,self.k)]]
        if self.position=="query":q=self.gate(q,x)
        if self.position=="key":k=self.gate(k,x)
        if self.position=="value":v=self.gate(v,x)
        return q,k,v
    def finish(self,v,x):
        if self.position=="sdpa":v=self.gate(v,x)
        y=self.wo(v.transpose(1,2).flatten(-2))
        return self.gate(y.unsqueeze(1),x).squeeze(1) if self.position=="output" else y
    def forward(self,x,mask=None):
        return self.finish(sdpa(*self.project(x),mask=mask,causal=mask is None),x)
