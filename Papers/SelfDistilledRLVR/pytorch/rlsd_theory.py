"""Finite distributions at one fixed prefix. Teacher gradients are stopped."""
import torch
from Papers.SelfDistilledRLVR.pytorch.rlsd import kl_decomposition
def score_statistics(P,w,score):
    bar=w@P;D=P-bar;grad=-P@score;marginal=-bar@score;deviation=-D@score
    cov=D.T@(w[:,None]*D)
    return grad,marginal,deviation,(w*deviation.square().sum(-1)).sum(),(cov*(score@score.T)).sum()
def teacher_drift(old_t,new_t,old_s,new_s,w):
    loss=lambda t,s:kl_decomposition(t,w,s)[0]
    a,b,c=loss(old_t,old_s),loss(old_t,new_s),loss(new_t,new_s)
    return c-a,b-a,c-b
def policy_surrogate(log_new,log_old,adv,valid,eps=.2):
    """GRPO per response in Eq. 2, with a second mean over responses."""
    r=(log_new-log_old.detach()).exp();a=adv.detach()
    g=torch.minimum(r*a,r.clamp(1-eps,1+eps)*a)*valid
    return -(g.sum(-1)/valid.sum(-1).clamp_min(1)).mean()
