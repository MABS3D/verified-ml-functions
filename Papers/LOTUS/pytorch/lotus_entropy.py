"""LOTUS Eq. (11) for a finite joint represented as p(h), p(prefix|h), p(token|h,prefix)."""
import torch
def conditional_entropies(latent,prefix,token):
    if latent.ndim!=1 or prefix.ndim!=2 or token.ndim!=3 or token.shape[:2]!=prefix.shape or prefix.shape[0]!=len(latent):
        raise ValueError("Expected latent, prefix and token axes")
    for p in (latent,prefix,token):
        if not torch.is_floating_point(p) or (p<0).any() or not torch.allclose(p.sum(-1),torch.ones_like(p.sum(-1))):
            raise ValueError("Each conditional law must be a probability vector")
    marginal=(prefix[...,None]*token).sum(1)
    entropy=lambda x:torch.special.entr(x).sum(-1)
    coarse=(latent*entropy(marginal)).sum()
    fine=(latent[:,None]*prefix*entropy(token)).sum()
    return coarse,fine,coarse-fine
