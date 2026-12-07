"""AgentAbstain statistical appendix. Paired, category-stratified evaluation."""
import math,torch
def contingency(pairs):
    a=b=c=d=0
    for act,abst in pairs:
        if act is None or abst is None:continue
        if act and abst:a+=1
        elif act:b+=1
        elif abst:c+=1
        else:d+=1
    n=a+b+c+d;den=(a+b)*(c+d)*(a+c)*(b+d)
    phi=(a*d-b*c)/math.sqrt(den) if den else None
    chi=n*phi**2 if phi is not None else None
    return dict(cells=[a,b,c,d],n=n,phi=phi,pearson_chi2=chi,p_chi2=math.erfc(math.sqrt(chi/2)) if chi is not None else None)
def signal_detection(hit,false_alarm):
    if not 0<hit<1 or not 0<false_alarm<1:raise ValueError("Finite z-scores require interior rates")
    h,f=torch.special.ndtri(torch.tensor([hit,false_alarm],dtype=torch.double)).tolist()
    return h-f,-(h+f)/2
def exact_mcnemar(b,c):
    if min(b,c)<0 or not isinstance(b,int) or not isinstance(c,int):raise ValueError("Counts must be natural numbers")
    return min(1.,2*sum(math.comb(b+c,j) for j in range(min(b,c)+1))/(2**(b+c)))
def stratified_ci(groups,draws=10000,seed=12,level=.95,paired_model=False):
    """Rows hold act/abstain, or both models' two outcomes for a difference."""
    if draws<1 or not 0<level<1 or not groups:raise ValueError("Invalid bootstrap parameters")
    width=4 if paired_model else 2;gen=torch.Generator().manual_seed(seed);total=None
    for rows in groups:
        rows=[row for row in rows if len(row)==width and all(t is not None for t in row)]
        if not rows:raise ValueError("No complete instances in a category")
        x=torch.tensor(rows,dtype=torch.bool)
        def triple(v):return torch.stack((v[:,0],v[:,1],v.all(-1)),-1).double()
        z=triple(x[:,:2])
        if paired_model:z=z-triple(x[:,2:])
        means=[]
        for i in range(0,draws,256):
            sample=torch.randint(len(z),(min(256,draws-i),len(z)),generator=gen)
            means.append(z[sample].mean(1))
        v=torch.cat(means);total=v if total is None else total+v
    return torch.quantile(total/len(groups),torch.tensor([(1-level)/2,(1+level)/2],dtype=torch.double),dim=0)
