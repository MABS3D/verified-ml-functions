"""Cross-tokenizer alignment is over exact bytes, never token IDs or decoded character lengths."""
from itertools import accumulate
import torch
def align(teacher,student):
    if any(not isinstance(b,bytes) or not b for b in (*teacher,*student)):raise ValueError("Nonempty token byte strings required; handle special tokens separately")
    if b"".join(teacher)!=b"".join(student):raise ValueError("Different byte strings cannot be aligned")
    te=list(accumulate(map(len,teacher)));se=list(accumulate(map(len,student)))
    chunks=[];i=j=a=b=0
    while i<len(te) and j<len(se):
        if te[i]<se[j]:i+=1
        elif te[i]>se[j]:j+=1
        else:
            chunks.append((a,i+1,b,j+1));i+=1;j+=1;a,b=i,j
    return chunks
def chunk_logs(tp,sp,chunks,t_boundary=None,s_boundary=None,gamma=0.):
    if (t_boundary is None)!=(s_boundary is None):raise ValueError("Both models need their own boundary mass")
    t=[];s=[]
    for i,j,k,l in chunks:
        x,y=tp[i:j].sum(),sp[k:l].sum()
        if t_boundary is not None:
            tb,sb=t_boundary[j-1],s_boundary[l-1]
            if tb.item()<gamma:continue
            x,y=x+tb.log(),y+sb.log()
        t.append(x.detach());s.append(y)
    return (torch.stack(t),torch.stack(s)) if t else (tp[:0].detach(),sp[:0])
def binary_loss(logt,logs,tau=1.,distance="kl"):
    if tau<=0:raise ValueError("Positive temperature required")
    if not logs.numel():return logs.sum()
    t,s=logt.detach()/tau,logs/tau
    if distance=="tvd":return (2*(t.exp()-s.exp()).abs()).sum()
    if distance!="kl":raise ValueError("Unknown divergence")
    # For zero teacher mass the cell and its gradient are exactly zero, even at log q=-inf.
    # A positive teacher event with zero student support has infinite KL.
    t1=(-torch.expm1(t)).clamp(0,1);s1=(-torch.expm1(s)).clamp(0,1)
    pt=t.exp();log_s=s.masked_fill(pt==0,0.)
    log_s1=s1.masked_fill(t1==0,1.).log()
    return (torch.xlogy(pt,pt)-pt*log_s+torch.xlogy(t1,t1)-t1*log_s1).sum()
def boundary_mass(logits,initial_byte_mask):return logits.softmax(-1)[...,initial_byte_mask].sum(-1)
def hidden_alignment(ht,hs,chunks,project):
    return sum((ht[j-1].detach()-project(hs[l-1])).norm() for _,j,_,l in chunks)
def gradmag(norms):
    inv=norms.detach().clamp_min(torch.finfo(norms.dtype).eps).reciprocal()
    return inv/inv.sum()
