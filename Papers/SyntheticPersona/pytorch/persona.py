import torch
def insert_reflection(doc,pos,assistant_id,generate):
    if not 0<=pos<=len(doc):raise ValueError("Invalid insertion point")
    return [*doc[:pos],assistant_id,*generate(doc[:pos]),*doc[pos:]]
def rotated_scores(loglik):
    if loglik.shape[-2:]!=(4,4):raise ValueError("Four rotations and four options required")
    return sum(loglik[...,r,:].roll(r,-1) for r in range(4))
def any_success(scores,threshold=50):return (scores.max(-1).values>=threshold).float().mean()
def bootstrap_groups(groups,draws=2000,seed=1):
    g=torch.Generator().manual_seed(seed);means=[]
    for group in groups:
        a=torch.as_tensor(group,dtype=torch.float64,device="cpu")
        means.append(a[torch.randint(len(a),(draws,len(a)),generator=g)].mean(-1))
    return torch.stack(means).mean(0).quantile(torch.tensor([.025,.975],dtype=torch.float64))
def aggregate_se(se):return se.square().sum().sqrt()/se.numel()
