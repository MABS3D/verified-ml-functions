import math,torch
def latent_block(h,project,advance,k):
    zs=[]
    for _ in range(k):
        z=project(h);zs.append(z);h=advance(z)
    return zs
def action_loss(token_logp,action_mask,mode_mask):
    return -(token_logp*(action_mask|mode_mask)).sum(-1).mean()
def trajectory_rewards(correct,latent_turns,turns,valid,length_scale,progress,alpha=.3):
    f=latent_turns/turns.clamp_min(1);fmt=torch.where(correct,1+alpha*f,-alpha*f)
    d=.5*(1+math.cos(math.pi*min(1,max(0,progress))))
    return torch.where(valid,length_scale*(fmt+d*(f-f.mean()).abs()),-1.)
def grpo(new,old,ref,rewards,mask,eps=.2,beta=.01):
    adv=(rewards-rewards.mean())/rewards.std(correction=0).clamp_min(1e-8)
    ratio=(new-old.detach()).exp();kl=ref.detach()-new
    gain=torch.minimum(ratio*adv[:,None],ratio.clamp(1-eps,1+eps)*adv[:,None])-beta*(kl.exp()-kl-1)
    return -((gain*mask).sum(-1)/mask.sum(-1).clamp_min(1)).mean()
