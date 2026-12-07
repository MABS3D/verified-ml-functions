"""Selective Latent Thinking, Appendix routing policy, Eqs. 13–26."""
import torch
from torch import nn
class SelectiveRoutes(nn.Module):
    def __init__(self,width,vocab,rank=8,routes=3,gate_width=None,scale=1.):
        super().__init__();gate_width=gate_width or width
        self.gate=nn.Sequential(nn.Linear(width,gate_width),nn.GELU(),nn.Linear(gate_width,routes))
        self.A=nn.Parameter(torch.randn(routes,rank,width)*width**-.5)
        self.B=nn.Parameter(torch.zeros(routes,vocab,rank));self.scale=scale
    def forward(self,h,base,route=None,emission=None,phase=2,generator=None):
        """One decision per hidden state. Phase 1 conditions on a fixed route."""
        if phase not in (1,2) or (phase==1 and route is None):raise ValueError("Phase 1 requires assigned routes")
        g=self.gate(h).log_softmax(-1)
        if route is None:route=torch.multinomial(g.exp().reshape(-1,g.shape[-1]),1,generator=generator).reshape(h.shape[:-1])
        a=torch.einsum("...rd,...d->...r",self.A[route],h)
        z=base+self.scale*torch.einsum("...vr,...r->...v",self.B[route],a);e=z.log_softmax(-1)
        if emission is None:emission=torch.multinomial(e.exp().reshape(-1,e.shape[-1]),1,generator=generator).reshape(h.shape[:-1])
        ep=e.gather(-1,emission[...,None]).squeeze(-1)
        return dict(route=route,emission=emission,logits=z,gate_logp=g,emission_logp=ep,
                    policy_logp=ep if phase==1 else ep+g.gather(-1,route[...,None]).squeeze(-1))
def compression_reward(correct,latent,think,price):
    if (think<=0).any() or (latent<0).any() or (latent>think).any():raise ValueError("Invalid reasoning counts")
    return correct.to(torch.float32)-price*(1-latent/think)
