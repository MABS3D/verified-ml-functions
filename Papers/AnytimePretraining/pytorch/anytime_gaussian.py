"""Rischio dell'SGD online gaussiano. Tutte le operazioni seguono il dtype e il device degli ingressi."""
import itertools
import math
import torch

def _validate(factor,w,rates,variance,s,n):
    if factor.ndim!=2 or w.ndim!=1 or factor.shape[0]!=w.shape[0] or factor.shape[1]<1 or rates.ndim!=1 or variance.ndim!=0:
        raise ValueError("attesi fattore d×r, peso d, rate T e varianza scalare")
    if min(s,n)<0 or n==0 or s+n>len(rates)+1 or variance.detach().item()<0:
        raise ValueError("finestra o varianza non ammissibile")
    if not all(x.device==w.device and x.dtype==w.dtype for x in (factor,rates,variance)) or not w.is_floating_point():
        raise ValueError("device e dtype devono coincidere")
def exact(factor,w,rates,variance,s,n):
    """Secondi momenti non centrati e covarianze fra ogni coppia di iterate, in base arbitraria."""
    _validate(factor,w,rates,variance,s,n)
    H=factor@factor.T; eye=torch.eye(len(w),dtype=w.dtype,device=w.device)
    m=w; cov=torch.outer(w,w);means=[m];blocks=[[cov]]
    for eta in rates.unbind():
        step=eye-eta*H
        # The transpose and update order matter for noncommuting covariances.
        cross=[row[-1]@step.T for row in blocks]
        cov=cov-eta*(H@cov+cov@H)+eta.square()*(2*H@cov@H+(torch.trace(H@cov)+variance)*H)
        for row,v in zip(blocks,cross):row.append(v)
        blocks.append([v.T for v in cross]+[cov])
        m=step@m;means.append(m)
    joint=torch.stack([torch.stack(row) for row in blocks])
    mean2=joint[s:s+n,s:s+n].mean((0,1))
    risk=(torch.trace(H@mean2)+variance)/2
    return dict(mean=torch.stack(means),cross=joint,averaged_second=mean2,risk=risk,excess=risk-variance/2)

def quadrature(factor,w,rates,variance,s,n,limit=250000):
    """Integra l'effettivo SGD cronologico. Regola gaussiana esatta fino al grado cinque per coordinata fresca."""
    _validate(factor,w,rates,variance,s,n)
    rank=factor.shape[1];branches=2*3**rank
    if branches**len(rates)>limit:raise ValueError("la quadratura diretta eccede il limite di traiettorie")
    coords=torch.tensor(list(itertools.product(range(3),repeat=rank)),device=w.device,dtype=torch.long)
    grid=w.new_tensor([-math.sqrt(3),0.,math.sqrt(3)])[coords]
    px=w.new_tensor([1/6,2/3,1/6])[coords].prod(-1)
    x=(grid@factor.T).repeat_interleave(2,dim=0)
    # Any independent centered label error with this second moment gives the same answer.
    eps=w.new_tensor([-1.,1.]).repeat(len(grid))*variance.sqrt()
    weights=px.repeat_interleave(2)/2;prob=w.new_ones(1)
    paths=w[None,None,:]
    for eta in rates.unbind():
        last=paths[:,-1,:]
        new=last[:,None,:]-eta*((last@x.T)-eps)[...,None]*x
        prev=paths[:,None,:,:].expand(-1,len(x),-1,-1)
        paths=torch.cat([prev,new[:,:,None,:]],dim=2).reshape(-1,paths.shape[1]+1,len(w))
        prob=(prob[:,None]*weights).reshape(-1)
    mean=torch.einsum("b,bti->ti",prob,paths)
    joint=torch.einsum("b,bti,bsj->tsij",prob,paths,paths)
    avg=paths[:,s:s+n,:].mean(1);m2=torch.einsum("b,bi,bj->ij",prob,avg,avg)
    # Independent quadrature for the test example, including its label.
    risk=(prob[:,None]*weights[None,:]*(avg@x.T-eps).square()).sum()/2
    return dict(mean=mean,cross=joint,averaged_second=m2,risk=risk,excess=risk-variance/2)
