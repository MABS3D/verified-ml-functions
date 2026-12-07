"""Momenti delle matrici SGD per una legge finita e riuso dello stesso dataset."""
import itertools
import torch


def _atoms(rows, prob, eta):
    if rows.ndim != 2 or not rows.is_floating_point() or prob.shape != (len(rows),) or not len(rows) or eta.ndim:
        raise ValueError("forma non valida per feature, probabilità o passo")
    if any(v.device != rows.device or v.dtype != rows.dtype for v in (prob, eta)):
        raise ValueError("le quantità devono condividere dispositivo e dtype")
    if not torch.isfinite(rows).all() or not torch.isfinite(prob).all() or not torch.isfinite(eta) or (prob < 0).any() or not torch.isclose(prob.sum(),prob.new_ones(())):
        raise ValueError("legge discreta o passo non valido")
    eye = torch.eye(rows.shape[1],dtype=rows.dtype,device=rows.device)
    samples = eye - eta*(rows[:,:,None]*rows[:,None,:])
    mean = torch.einsum("s,sij->ij",prob,samples)
    d2 = rows.square().sum(-1).amax()
    if eta < 0 or eta*d2 > 2:
        raise ValueError("il limite richiede 0 ≤ eta max||x||² ≤ 2")
    return eye,samples,mean,d2


def fresh_moments(rows,prob,eta,n):
    """E||P-R^n||²_F dalla ricorrenza esatta del secondo momento, senza enumerare i dataset."""
    if not isinstance(n,int) or n<0: raise ValueError("N deve essere un intero non negativo")
    eye,a,r,d2 = _atoms(rows,prob,eta)
    moment = eye
    for _ in range(n):
        moment = (prob[:,None,None]*(a@moment@a.transpose(-2,-1))).sum(0)
    mean = torch.linalg.matrix_power(r,n)
    return dict(mean=mean,error=torch.trace(moment)-mean.square().sum(),
                single=(prob*(a-r).square().sum((-1,-2))).sum(),bound=n*eta.square()*d2.square())


def replay_moments(rows,prob,eta,n,segments,*,max_datasets=100000):
    """Somma esatta su dataset IID. Ogni segmento visita indici distinti dello stesso dataset."""
    if not isinstance(n,int) or n<0: raise ValueError("N deve essere un intero non negativo")
    eye,a,r,d2 = _atoms(rows,prob,eta)
    segments = tuple(tuple(s) for s in segments)
    if any(len(set(s))!=len(s) or any(type(i)!=int or not 0<=i<n for i in s) for s in segments):
        raise ValueError("ogni segmento deve provenire da una permutazione del dataset")
    if len(rows)**n>max_datasets: raise ValueError("enumerazione oltre il limite dichiarato")
    dataset=torch.tensor(list(itertools.product(range(len(rows)),repeat=n)),device=rows.device,dtype=torch.long)
    mass=prob[dataset].prod(1)
    product=eye.expand(len(mass),-1,-1)
    for s in segments:
        for i in s:
            product=a[dataset[:,i]]@product
    steps=sum(map(len,segments))
    target=torch.linalg.matrix_power(r,steps)
    err=(mass*(product-target).square().sum((-1,-2))).sum()
    return dict(mean=(mass[:,None,None]*product).sum(0),target=target,error=err,
                bound=len(segments)*steps*eta.square()*d2.square())


def noiseless(eta,k,n):
    """X uniforme su 0 e 1, peso vero uno. Rischio effettivo e minimo su 0 < eta ≤ 1."""
    if eta.ndim or not isinstance(n,int) or not isinstance(k,int) or n<0 or k<1 or not 0<eta<=1:
        raise ValueError("richiesti 0 < eta ≤ 1, K positivo e N non negativo")
    def natpow(v,m):
        acc=torch.ones_like(v)
        while m:
            if m&1: acc=acc*v
            m//=2
            if m: v=v*v
        return acc
    base=(1+natpow(1-eta,2*k))/2
    return natpow(base,n)/4,natpow(eta.new_tensor(.5),n)/4
