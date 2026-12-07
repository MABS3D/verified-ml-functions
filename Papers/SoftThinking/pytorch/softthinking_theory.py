"""Exhaustive marginalization over discrete reasoning paths. Only for small diagnostic trees."""
import torch
def exact_marginal(next_logits,answer,steps,prefix=()):
    if steps<0:raise ValueError("Nonnegative depth required")
    if steps==0:return answer(prefix)
    p=next_logits(prefix).softmax(-1)
    if p.ndim!=1:raise ValueError("Supply the categorical vector for one path")
    leaves=torch.stack([exact_marginal(next_logits,answer,steps-1,(*prefix,i)) for i in range(len(p))])
    return torch.tensordot(p,leaves,dims=1)
def quadratic_gap(logits,embedding):
    p=logits.softmax(-1);mu=p@embedding
    return p@embedding.square()-mu.square(),p@(embedding-mu).square()
