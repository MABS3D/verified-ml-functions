"""Ouro v6. The optional learned halting head is separate from predictive entropy."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from Papers.Engram.pytorch.engram import accumulator

def exit_mass(logits):
    """Last axis has T-1 nonterminal hazard logits; always halt at T."""
    z=accumulator(logits)
    zero=torch.zeros_like(z.sum(-1,keepdim=True))
    surv=torch.cat((zero,F.logsigmoid(-z).cumsum(-1)),-1)
    logp=surv+torch.cat((F.logsigmoid(z),zero),-1)
    return logp.exp(),logp

def quantile_exit(p,q):
    if not 0<=q<=1:raise ValueError("q must be in [0,1]")
    return (p.cumsum(-1)[...,:-1]<q).sum(-1)+1

def stage1(losses,gate_logits,beta=.05,prior=None):
    p,lp=exit_mass(gate_logits)
    if p.shape!=losses.shape:raise ValueError("One exit distribution per token")
    return (p*(losses+beta*(lp if prior is None else lp-prior.log()))).sum(-1)

def stage2(losses,gate_logits,slope=50.,gamma=.005):
    if losses.shape!=gate_logits.shape or not losses.size(-1):raise ValueError("One raw hazard per step")
    gains=(losses[...,:-1]-losses[...,1:]).detach().clamp_min(0)
    target=1-(slope*(gains-gamma)).sigmoid()
    return F.binary_cross_entropy_with_logits(gate_logits[...,1:],target,reduction="none").sum(-1)/losses.size(-1)

class Ouro(nn.Module):
    def __init__(self,body,readout,d):
        super().__init__();self.body=body;self.readout=readout;self.gate=nn.Linear(d,1)
    def forward(self,h,k,*args):
        if k<1:raise ValueError("Positive depth")
        logits=[];gates=[]
        for _ in range(k):
            h=self.body(h,*args);logits.append(self.readout(h));gates.append(self.gate(h).squeeze(-1))
        return torch.stack(logits,-2),torch.stack(gates,-1)

def reachability(hidden,context,steps):
    """Appendix B.5 actual unmasked threshold network. Column j encodes edges from j."""
    n=hidden.shape[0]
    if hidden.shape!=(n,n) or context.shape!=(n,n) or n<1:raise ValueError("Expected paired square adjacency matrices")
    suffix=context.bool()|torch.eye(n,dtype=torch.bool,device=context.device)
    eye=torch.eye(n,device=context.device,dtype=torch.double)
    r=suffix.double()
    for _ in range(steps):
        # H=[I;R], K selects beta*I, Q selects R, V selects R. Upper half remains I.
        a=(math.log(4*n*n)*r).softmax(dim=0)
        r=(r+r@a > 1/(2*n)).double()
        r=(r+(hidden.double()@eye).relu() > 1/(2*n)).double()
    return r.bool()

def fit(E,terms,variables):
    return E+sum(a/(x+offset)**exp for (a,offset,exp),x in zip(terms,variables))
def capacity(n,universe,facts,p1,p2,params):
    return n*(math.log(universe)+math.log(facts)-p1-p2)/(params*math.log(2))
