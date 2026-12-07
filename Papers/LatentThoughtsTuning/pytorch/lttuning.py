import torch
def latent_positions(logits,target,tau):return logits.softmax(-1).gather(-1,target[...,None]).squeeze(-1)<tau
def prediction(logits,emb,thinking_id,temperature=1.,top_p=1.):
    if temperature<=0 or not 0<top_p<=1:raise ValueError("Invalid sampling parameters")
    dtype=torch.float64 if logits.dtype==torch.float64 else torch.float32
    x=(logits.to(dtype)/temperature).clone();x[...,thinking_id]=-torch.inf
    z,i=x.sort(-1,descending=True);p=z.softmax(-1);z=z.masked_fill(p.cumsum(-1)-p>=top_p,-torch.inf)
    return (z.softmax(-1)[...,None]*emb[i].to(dtype)).sum(-2).to(emb.dtype)
def fusion(a,h,e):return a*h+(1-a)*e
def optimal(hvar,evar,cov,penalty,distance):
    den=hvar+evar-2*cov+penalty*distance**2
    return min(1.,max(0.,(evar-cov)/den)) if den>0 else 0.
def risk(a,h,e,r,w,d):return a*a*h+(1-a)**2*e+2*a*(1-a)*r+w*a*a*d*d
