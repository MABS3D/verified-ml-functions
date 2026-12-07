"""Coconut continuous inputs, on the sequence axis. last_hidden may recompute a prefix."""
import torch
import torch.nn.functional as F
def roll(prefix,last_hidden,k):
    if k<0:raise ValueError("Nonnegative number of thoughts")
    for _ in range(k):
        h=last_hidden(prefix)[:,-1:]
        prefix=torch.cat((prefix,h),1)
    return prefix
def curriculum(steps,k,c):return k*c,steps[k:]
def suffix_loss(prefix,suffix,embed,head,last_hidden,k):
    if suffix.size(1)<2:raise ValueError("Supply end-of-thought and at least one target")
    p=roll(prefix,last_hidden,k)
    h=last_hidden(torch.cat((p,embed(suffix[:,:-1])),1))[:,p.size(1):]
    return F.cross_entropy(head(h).float().flatten(0,1),suffix[:,1:].flatten())
