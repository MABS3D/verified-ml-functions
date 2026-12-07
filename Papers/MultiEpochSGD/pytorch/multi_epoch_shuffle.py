"""Riutilizzo del rumore con Hessiana scalare costante. Riferimento differenziabile in FP64."""
import itertools
import math
import torch

def _check(k,n):
    if not isinstance(k,int) or not isinstance(n,int) or k<0 or n<1:
        raise ValueError("sono richiesti K ≥ 0 e N ≥ 1")

def geometric_risk(l,theta,sigma2,eta,k,n):
    """I tre termini di G.1 dopo la media su tutti i rimescolamenti indipendenti."""
    _check(k,n)
    if not (l>0 and sigma2>=0 and 0<eta*l<=1):raise ValueError("richiesti lambda, eta positivi e eta*lambda <= 1")
    q=1-eta*l;a=q.pow(n);z=q.pow(k*n)
    return torch.stack((l*theta**2*z**2/2,sigma2/n*(1-z)*(a-z)/(1+a),
        eta*sigma2*l/2*(1-z**2)/(2-eta*l)))

def collision_gram(l,theta,sigma2,eta,k,n):
    _check(k,n);q=1-eta*l
    slot=torch.arange(k*n,device=q.device);epoch=slot//n;pos=slot%n
    C=torch.where(epoch[:,None]==epoch[None,:],(pos[:,None]==pos[None,:]).to(q),q.new_tensor(1/n))
    w=q.pow(slot)
    return l/2*((q.pow(k*n)*theta).square()+eta.square()*l*sigma2*(w@C@w))

def exhaustive_risk(l,theta,sigma2,eta,k,n):
    """Esegue SGD in ordine cronologico per ogni dataset di segni e ogni permutazione."""
    _check(k,n)
    if (2**n)*math.factorial(n)**k>50000:raise ValueError("enumerazione limitata a 50.000 traiettorie")
    device=eta.device
    signs=torch.tensor(list(itertools.product((-1.,1.),repeat=n)),dtype=eta.dtype,device=device)
    orders=torch.tensor(list(itertools.product(itertools.permutations(range(n)),repeat=k)),dtype=torch.long,device=device).reshape(-1,k*n) if k else torch.empty((1,0),dtype=torch.long,device=device)
    x=l.sqrt();labels=signs*sigma2.sqrt()
    error=torch.broadcast_to(theta,(len(signs),len(orders)))
    for t in range(k*n):
        y=labels[:,orders[:,t]]
        error=error-eta*x*(x*error-y)
    return l/2*error.square().mean()
