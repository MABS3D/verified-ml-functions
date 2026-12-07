"""Dataset Decomposition v2. Each source token occurs in exactly one adjacent slice."""
import random
from collections import defaultdict
import torch
def spans(n,cap=4096):
    if cap<1 or cap&(cap-1) or n<0:raise ValueError("Nonnegative length and power-of-two cap required")
    i=0
    while i<n:
        size=min(cap,1<<((n-i).bit_length()-1));yield i,i+size;i+=size
def buckets(docs,cap=4096):
    result=defaultdict(list)
    for doc in docs:
        for i,j in spans(len(doc),cap):result[j-i].append(doc[i:j])
    return dict(result)
def vsl_batches(buckets,budget,odds,rng):
    work={s:list(v) for s,v in buckets.items()};[rng.shuffle(v) for v in work.values()]
    while True:
        enabled=[s for s,v in work.items() if s<=budget and budget%s==0 and len(v)>=budget//s and odds.get(s,0)>0]
        if not enabled:return
        s=rng.choices(enabled,[odds[t] for t in enabled])[0];yield torch.as_tensor([work[s].pop() for _ in range(budget//s)])
def average_context(lengths):return sum(n*(n-1) for n in lengths)/(2*sum(lengths))
def packed_targets(ids,docs,ignore=-100):
    y=torch.full_like(ids,ignore);y[:,:-1]=torch.where((docs[:,:-1]>=0)&(docs[:,:-1]==docs[:,1:]),ids[:,1:],ignore);return y
