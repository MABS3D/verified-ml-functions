"""Varianza del lemma G.2 su tutti i dataset e i rimescolamenti, nei casi enumerabili."""
import itertools
import math
import torch


def shuffled_variance(atoms,p,eta,v,n,k,*,limit=200000):
    if type(n)!=int or type(k)!=int or min(n,k)<1:raise ValueError("N e K devono essere interi positivi")
    if atoms.ndim!=2 or len(atoms)==0 or atoms.shape[1]==0 or p.shape!=(len(atoms),) or eta.ndim or v.ndim:
        raise ValueError("dimensioni incompatibili")
    if not atoms.is_floating_point() or any(q.dtype!=atoms.dtype or q.device!=atoms.device for q in (p,eta,v)):
        raise ValueError("dtype o dispositivo incompatibile")
    if not all(torch.isfinite(q).all() for q in (atoms,p,eta,v)) or (p<0).any() or not torch.isclose(p.sum(),p.new_ones(())):
        raise ValueError("legge discreta non valida")
    if n>12 or len(atoms)**n*math.factorial(n)**k>limit:raise ValueError("troppe traiettorie da enumerare")
    d2=atoms.square().sum(-1).amax()
    if eta<=0 or eta*d2>1 or v<0:raise ValueError("richiesti 0 < eta D² ≤ 1 e varianza non negativa")
    cov=atoms.T@(p[:,None]*atoms)
    eig=torch.linalg.eigvalsh(cov)
    if (eig<=0).any():raise ValueError("il lemma richiede una covarianza definita positiva")
    perms=list(itertools.permutations(range(n)))
    orders=torch.tensor([sum(s,()) for s in itertools.product(perms,repeat=k)],device=atoms.device)
    words=torch.tensor(list(itertools.product(range(len(atoms)),repeat=n)),device=atoms.device)
    dataset=atoms[words].repeat_interleave(len(orders),0)
    weights=(p[words].prod(-1)/len(orders)).repeat_interleave(len(orders))
    order=orders.repeat(len(words),1)
    count=len(dataset);d=atoms.shape[1]
    rowids=torch.arange(count,device=atoms.device)
    ids=torch.arange(n,device=atoms.device)
    gain=atoms.new_zeros((count,d,n));mean_gain=torch.zeros_like(gain)
    R=torch.eye(d,device=atoms.device,dtype=atoms.dtype)-eta*cov
    for j in order.T:
        x=dataset[rowids,j]
        unit=(ids[None,:]==j[:,None]).to(atoms.dtype)
        inject=eta*x[:,:,None]*unit[:,None,:]
        gain=gain-eta*x[:,:,None]@(x[:,None,:]@gain)+inject
        mean_gain=R@mean_gain+inject
    risk=lambda a:v/2*(weights*((cov@a)*a).sum((1,2))).sum()
    # Formula spettrale. Le potenze intere ammettono anche eta*lambda = 1.
    q=1-eta*eig;a=q.pow(n);b=q.pow(k*n)
    cross=(v/n*(1-b)*(a-b)/(1+a)).sum()
    within=(eta*v/2*eig*(1-b.square())/(2-eta*eig)).sum()
    bound=v*eta.pow(3)*d2.square()*eig.sum()*k**3*n*math.sqrt(n)
    return dict(actual=risk(gain),proxy_trajectory=risk(mean_gain),proxy=cross+within,
                bound=bound,cross=cross,within=within,paths=count)
