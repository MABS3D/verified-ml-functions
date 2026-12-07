"""Finite action-space checks of local and sequence OPD objectives."""
import torch
def conditional_kl(lps,lpt):
    return (lps.exp()*(lps-lpt)).sum(-1)
def tree_kl(root,teacher_root,children,teacher_children):
    """Normalized log-probabilities; last two axes of children are root/child actions."""
    return conditional_kl(root,teacher_root)+(root.exp()*conditional_kl(children,teacher_children)).sum(-1)
def local_opd(root,teacher_root,children,teacher_children):
    """Score surrogate at a sampled frozen prefix distribution (paper Eq. 3)."""
    r=root.detach();p=r.exp();c=children.detach()
    return (p*(teacher_root.detach()-r)*root).sum(-1)+(p*(c.exp()*(teacher_children.detach()-c)*children).sum(-1)).sum(-1)
