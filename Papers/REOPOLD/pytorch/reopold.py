import math,torch
def energy(credit,prob):return credit.square()*(1-prob.square().sum(-1))
def loss(new,old,teacher,ent,valid,step,switch,lam=.5,beta=.5,delta=None):
    if not 0<lam<1 or not 0<beta<=1:raise ValueError("Invalid relaxation or selection fraction")
    floor=math.log(lam)/(1-lam);valid=valid.bool()
    if not valid.any():return new.sum()*0
    with torch.no_grad():
        raw=teacher-new if delta is None else delta
        mask=valid&(raw>=floor) if step<switch else valid&(ent>=ent[valid].float().quantile(1-beta))
        credit=raw.clamp_min(floor)
    return -(((new-old.detach()).exp()*credit)*mask).sum()/mask.sum().clamp_min(1)
def retention(scored,mask):return ((scored*mask).sum(-1)/mask.sum(-1).clamp_min(1)).mean()
def jensen_upper(t,s,l):return torch.logaddexp(t+math.log1p(-l),s+math.log(l)).sub(s)/(1-l)
