import torch
def groups(correct):
    return correct.bool().any(-1)&~correct.bool().all(-1)
def advantage(reward):
    return (reward-reward.mean(-1,True))/reward.std(-1,correction=0,keepdim=True).clamp_min(1e-8)
def overlong(length,maximum,buffer):
    if buffer<=0:raise ValueError("Positive overlength buffer required")
    return ((maximum-buffer-length)/buffer).clamp(-1.,0.)
def objective(new,old,adv,mask,lo=.2,hi=.28,entropy=None,bonus=0.):
    r=(new-old.detach()).exp();a=adv.detach()
    if a.ndim==r.ndim-1:a=a.unsqueeze(-1)
    gain=torch.minimum(r*a,r.clamp(1-lo,1+hi)*a)
    if entropy is not None:gain=gain+bonus*entropy
    return -(gain*mask).sum()/mask.sum().clamp_min(1)
def gae(r,v,discount,lam):
    d=r+discount*v[...,1:]-v[...,:-1];g=torch.zeros_like(d[...,-1]);out=[]
    for t in reversed(d.unbind(-1)):
        g=t+discount*lam*g;out.append(g)
    return torch.stack(list(reversed(out)),-1)
