"""Width/depth growth operators in arXiv:2405.15319v2, Appendix A."""
import math,torch
import torch.nn.functional as F
def grow_embedding(e,more,mode="zero",mask=0.):
    if more<0:raise ValueError("Growth only")
    if mode=="direct":return e[:,torch.arange(e.shape[1]+more,device=e.device)%e.shape[1]]
    suffix=e.new_zeros(e.shape[0],more) if mode=="zero" else torch.randn(e.shape[0],more,device=e.device,dtype=e.dtype)*mask
    return torch.cat((e,suffix),-1)
def masked_linear(x,w,rate,old_rows):
    y=F.linear(x,w);return torch.cat((y[...,:old_rows],rate*y[...,old_rows:]),-1)
def grow_rms(gain,total,eps=0.):
    n=gain.numel()
    if not n<=total:raise ValueError("Growth only")
    g=torch.cat((math.sqrt(n/total)*gain,torch.ones(total-n,device=gain.device,dtype=gain.dtype)))
    return g,eps*n/total
def grow_transformer(w,B):
    # Stored Linear.weight layouts are [out, in]. In (40), transpose the published B_emb
    # to obtain a [V,D] head from W_head[V,d] and the declared B_emb[D,d].
    emb=B["emb"];out={"embed":w["embed"]@emb.T,"head":w["head"]@emb.T}
    for name in ("q","k","v"):out[name]=B[name]@w[name]@emb.T
    out["o"]=emb@w["o"]@B["v"].T
    for name in ("up","gate"):out[name]=B["mlp"]@w[name]@emb.T
    out["down"]=emb@w["down"]@B["mlp"].T
    for name in ("norm1","norm2"):out[name]=emb@w[name]
    return out
def depth_transform(per_layer,coefs):return {name:torch.einsum("jl,l...->j...",coefs[name],stack) for name,stack in per_layer.items()}
def noise(w,alpha,d,l,output=False,generator=None):
    variance=1/(d*l*l) if output else 2/(5*d)
    return (1-alpha)*w+alpha*torch.randn(w.shape,device=w.device,dtype=w.dtype,generator=generator)*math.sqrt(variance)
def width_growth_objective(growth,small,forward,batch,loss):
    return loss(forward(growth(small),batch[0]),batch[1])
