import torch
import torch.nn.functional as F
def latent(f,e,prefix_cache,r,all_states=False):
    if r<0:raise ValueError("Nonnegative refinements")
    h=f(e,prefix_cache);states=[h]
    for _ in range(r):h=f(e+h,prefix_cache);states.append(h)
    return states if all_states else h
def masked_ce(logits,y):
    return F.cross_entropy(logits.float().reshape(-1,logits.size(-1)),y.reshape(-1),ignore_index=-100,reduction="sum")/(y!=-100).sum().clamp_min(1)
def objective(ans_logits,ans,step_logits,step,w=1.):return masked_ce(ans_logits,ans)+w*masked_ce(step_logits,step)
def factorized(logprobs,target):return logprobs.gather(-1,target[...,None]).squeeze(-1).sum(-1)
def auxiliary(decoder,grid,steps,embed):
    # For step t, its c-1 latent prefix positions and final latent anchor come from iteration t.
    logits=[]
    for i,ids in enumerate(steps):
        h=grid[i+1][:,i]
        inp=torch.cat((h[:,-1:],embed(ids[:,:-1].clamp_min(0))),1)
        logits.append(decoder(h[:,:-1],inp))
    return logits
