import torch
from torch import nn
import torch.nn.functional as F
class HybridGate(nn.Module):
    def __init__(self,d,c=8.,rmin=.9):
        super().__init__();self.r=nn.Linear(d,d);self.i=nn.Linear(d,d);self.c=c
        ac=torch.empty(d).uniform_(rmin,.999)
        self.lam=nn.Parameter(torch.expm1(-ac.log()/c).log())
    def forward(self,token,logits,emb,think,tau=.6):
        p=(logits.float()/tau).softmax(-1);h=F.normalize(p,dim=-1)@emb.float()
        loga=-self.c*F.softplus(self.lam.float())*self.r(token).float().sigmoid()
        z=loga.exp()*token+(-torch.expm1(2*loga)).sqrt()*(self.i(token).float().sigmoid()*h)
        return torch.where(think[...,None],z.to(token.dtype),token)
def objective(logp,rewards,mask,kl,beta):
    a=(rewards-rewards.mean())/rewards.std(correction=0).clamp_min(1e-8)
    return -((logp*mask).sum(-1)/mask.sum(-1).clamp_min(1)*a.detach()).mean()+beta*kl
