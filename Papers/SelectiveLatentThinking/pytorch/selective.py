import torch
from torch import nn
import torch.nn.functional as F
def accepted(conf,tau):return (conf>tau).long().cumprod(-1).sum(-1)
def reliable(draft,base,k=3):
    return ((draft.argmax(-1,True)==base.topk(k).indices).any(-1)&(base.argmax(-1,True)==draft.topk(k).indices).any(-1))
class Compressor(nn.Module):
    def __init__(self,d,n):
        super().__init__();self.pos=nn.Parameter(torch.randn(n,d)*.02);self.query=nn.Parameter(torch.zeros(1,1,d))
        self.attn=nn.MultiheadAttention(d,1,batch_first=True)
    def forward(self,x,valid=None):
        x=x+self.pos[:x.size(1)]
        return self.attn(self.query.expand(len(x),1,-1),x,x,key_padding_mask=None if valid is None else ~valid,need_weights=False)[0]
def decode_loss(draft,base,gate,weights,lam):
    y=reliable(draft,base).to(gate.dtype)
    return -(base.detach().softmax(-1)*draft.log_softmax(-1)).sum()+lam*F.binary_cross_entropy_with_logits(gate,y,weight=weights,reduction="sum")
def reward(ok,calls,a,b):return ok*(a-b*calls)
def route(score,cost,lam):return (score+lam*cost).argmin(-1)
def top_kl(logits,ids,prob):return (torch.xlogy(prob,prob)-prob*logits.log_softmax(-1).gather(-1,ids)).sum(-1).mean()
def perturbed(q,emb,idx,noise,temp):return (((q.log()+noise)/temp).softmax(-1).unsqueeze(-1)*emb[idx]).sum(-2)
def dual_clip(r,a,eps=.2,c=3.):
    s=torch.minimum(r*a,r.clamp(1-eps,1+eps)*a)
    return torch.where(a>=0,s,torch.maximum(s,c*a))
def grpo(new,old,rewards,mask,eps=.2,c=3.):
    a=(rewards-rewards.mean())/rewards.std(correction=0).clamp_min(1e-8)
    s=dual_clip((new-old.detach()).exp(),a[:,None],eps,c)
    return -((s*mask).sum(-1)/mask.sum(-1).clamp_min(1)).mean()
def dual_update(lam,eta,rho,latent_fraction):return max(0.,lam+eta*(rho-float(latent_fraction.mean())))
