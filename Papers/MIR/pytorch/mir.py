import math,torch
def corrupt(ids,mask_id,low,high,eligible=None,generator=None):
    if not 0<=low<=high<=1:raise ValueError("Invalid probability range")
    rate=torch.rand((len(ids),1),device=ids.device,generator=generator)*(high-low)+low
    selected=torch.rand(ids.shape,device=ids.device,generator=generator)<rate
    if eligible is not None:selected=selected&eligible
    return ids.masked_fill(selected,mask_id),selected
def objective(clean,masked,weight):return clean+weight*masked
def softq(n,u,e,a,b,alpha,rho):return e+(a*n**(-rho)+b*u**(-rho/(1+alpha)))**(alpha/rho)
def effective(u,r,star):return u-u*star*math.expm1(-r/star)
def fit_loss(pred,actual,delta=.001):
    x=pred.log()-actual.log();return torch.where(x.abs()<delta,x.square()/2,delta*(x.abs()-.5*delta)).sum()
def aic(rss,n,k):return n*math.log(rss/n)+2*k
