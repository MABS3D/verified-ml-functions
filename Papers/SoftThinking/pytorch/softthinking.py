import math,torch
def concept(logits,emb,top_n=None):
    x=logits.float() if logits.dtype!=torch.float64 else logits
    if top_n is None:return (x.softmax(-1)@emb.to(x.dtype)).to(emb.dtype)
    z,i=x.topk(top_n);return (z.softmax(-1).unsqueeze(-1)*emb[i].to(x.dtype)).sum(-2).to(emb.dtype)
def cold_step(logits,previous,threshold,consecutive):
    p=logits.float().log_softmax(-1);h=-(p.exp()*p).sum(-1)
    n=torch.where(h<threshold,previous+1,0);return n,n>=consecutive
def pass_at(n,c,k):
    if not (0<=c<=n and 1<=k<=n):raise ValueError("Invalid pass@k counts")
    return 1-math.comb(n-c,k)/math.comb(n,k)
