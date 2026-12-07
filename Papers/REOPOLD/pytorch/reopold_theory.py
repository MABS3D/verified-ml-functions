import torch
def sampled_energy(p):
    eye=torch.eye(len(p),device=p.device,dtype=p.dtype)
    return (p[:,None]*(eye-p).square()).sum()
def one_prefix_gradient(teacher,logits):
    p=logits.softmax(-1);r=teacher.log()-p.log()
    return p*(r-(p*r).sum())
def variable_length_objective(p,detach=False):
    a=p.new_tensor(.5).log()-p.log();b=p.new_tensor(.5).log()-torch.log1p(-p)
    if detach:a,b=a.detach(),b.detach()
    return p*a+(1-p)*b/2
