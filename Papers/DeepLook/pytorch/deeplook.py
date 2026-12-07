"""DeepLook v2. A segment sampler returns (tokens, confidence vector, finished).
This inference algorithm is distinct from the architecture's single-token entropy exit.
"""
from collections import defaultdict
import torch

def confidence(logits,k=20):
    if not 1<=k<=logits.size(-1):raise ValueError("Invalid top-k")
    return -logits.float().log_softmax(-1).topk(k).values.mean(-1)
def entropy(logits):
    lp=logits.float().log_softmax(-1);return -(lp.exp()*lp).sum(-1)
def trigger(history,before,window=8,q=.1,margin=.02):
    if len(history)<window:return False,None
    tau=float(torch.as_tensor(history[-window:],dtype=torch.float64).quantile(q))
    return (history[-1]<(1+margin)*tau if before else history[-1]<=tau),tau
def ratio(gap,lo,hi,base,s):
    u=lo+min(1,max(0,gap/s))*(hi-lo)
    return min(hi,max(lo,(u+base)/2))
def choose(alc,roll,curr,tau,frac):
    order=sorted(range(len(alc)),key=lambda i:(alc[i],roll[i]),reverse=True)
    passing=[i for i in order if alc[i]>=tau and alc[i]>curr]
    primary=passing[0] if passing else max(range(len(roll)),key=roll.__getitem__)
    return primary,[i for i in order[:max(1,int(len(order)*frac))] if i!=primary]
def vote(traces):
    scores=defaultdict(list)
    for answer,conf in traces:
        if answer is not None:scores[answer].append(conf)
    return max(scores,key=lambda a:(len(scores[a]),sum(scores[a])/len(scores[a]))) if scores else None
def decode(prefix,sample,extract,*,main=64,roll=64,look=16,horizon=3,branches=16,max_events=2,
           cap=1024,window=8,lo=.1,hi=.5,base=.1,s=.2):
    # sample receives prefix, max new tokens and a separate branch stream id.
    start=len(prefix);path=list(prefix);history=[];events=0;latched=False;pool=[]
    mean=lambda seq:sum(seq)/max(1,len(seq))
    def take(p,n,seed):
        tok,cs,done=sample(p,n,seed)
        if not (0<len(tok)<=n and len(tok)==len(cs)):raise ValueError("Sampler returned invalid segment")
        return list(tok),list(cs),done
    def finish(p,cs,done,seed):
        while not done and len(p)-start<cap:
            t,c,done=take(p,min(main,cap-len(p)+start),seed);p=p+t;cs=cs+c
        pool.append((extract(p),mean(cs)))
    cs=[];done=False
    while not done and len(path)-start<cap:
        n=cap-len(path)+start
        tokens,c,done=take(path,min(n,main),0);cur=mean(c);history.append(cur)
        latched,tau=trigger(history,latched,window)
        if not latched or events>=max_events or done:
            path+=tokens;cs+=c;continue
        events+=1;rows=[]
        for j in range(branches):
            seed=1+(events-1)*branches+j
            t,rc,end=take(path,min(n,roll),seed);future=path+t;points=[];e=end
            for _ in range(horizon):
                if e or len(future)-start>=cap:break
                u,v,e=take(future,min(look,cap-len(future)+start),seed);future+=u;points.append(mean(v))
            rows.append((t,rc,end,mean(points) if points else mean(rc),seed))
        a,side=choose([r[3] for r in rows],[mean(r[1]) for r in rows],cur,tau,ratio(max(0,tau-cur),lo,hi,base,s))
        for j in side:
            t,rc,end,_,seed=rows[j];finish(path+t,cs+rc,end,seed)
        t,rc,done,_,_=rows[a];path+=t;cs+=rc;history[-1]=mean(rc)
    pool.append((extract(path),mean(cs)));return vote(pool),path,events
