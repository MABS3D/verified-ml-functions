"""Passo armonico, minimi quadrati e rischio condizionato dell'appendice K.2."""
import argparse
import json
from pathlib import Path
import torch


def fit(x,y):
    if x.ndim<2 or x.shape[-2]<x.shape[-1] or x.shape[-1]<1 or y.shape!=x.shape[:-1]:
        raise ValueError('serve una matrice N per d e un vettore di N etichette per dataset')
    if x.dtype!=torch.float64 or y.dtype!=x.dtype or y.device!=x.device or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError('richiesti dati FP64 finiti e sullo stesso dispositivo')
    gram=x.transpose(-1,-2)@x
    l,info=torch.linalg.cholesky_ex(gram,check_errors=False)
    if (info!=0).any():
        raise ValueError('la matrice di Gram deve essere definita positiva')
    rhs=x.transpose(-1,-2)@y.unsqueeze(-1)
    return torch.cholesky_solve(rhs,l).squeeze(-1)


def conditional_risk(x,lam,noise=1.):
    if x.ndim<2 or lam.shape!=(x.shape[-1],) or x.shape[-2]<x.shape[-1] or x.shape[-1]<1:
        raise ValueError('dimensioni incompatibili')
    if x.dtype!=torch.float64 or lam.dtype!=x.dtype or x.device!=lam.device or not torch.isfinite(x).all() or not torch.isfinite(lam).all() or (lam<0).any() or not 0<=noise<float('inf'):
        raise ValueError('covarianza, varianza o tipo non valido')
    l,info=torch.linalg.cholesky_ex(x.mT@x,check_errors=False)
    if (info!=0).any():
        raise ValueError('la matrice di Gram deve essere definita positiva')
    # ||L^-1 diag(sqrt(lambda))||_F^2 = tr(H (X^T X)^-1).
    b=lam.sqrt().diag().expand(*x.shape[:-2],-1,-1)
    return noise*torch.linalg.solve_triangular(l,b,upper=False).square().sum((-1,-2))/2


def epoch_trace(x,y,start,orders,radius_sq=1.):
    if x.ndim!=2 or x.dtype!=torch.float64 or y.shape!=(len(x),) or start.shape!=(x.shape[1],) or x.shape[1]<1 or len(x)<1:
        raise ValueError('dimensioni incompatibili')
    if not 0<radius_sq<float('inf') or not ((x.square().sum(-1)<=radius_sq*(1+4e-15)).all() and torch.isfinite(x).all() and torch.isfinite(y).all() and torch.isfinite(start).all()):
        raise ValueError('dati non finiti o raggio non valido')
    if y.dtype!=x.dtype or start.dtype!=x.dtype or y.device!=x.device or start.device!=x.device or orders.device!=x.device or orders.ndim!=2 or orders.shape[1]!=len(x) or orders.dtype!=torch.long:
        raise ValueError('ordini, tipi o dispositivi incompatibili')
    if not torch.equal(orders.sort(1).values,torch.arange(len(x),device=x.device).expand_as(orders)):
        raise ValueError('ogni epoca deve essere una permutazione')
    w=start
    traj=[w]
    for k,perm in enumerate(orders.unbind()):
        rows=x[perm];labels=y[perm]
        for j,(row,label) in enumerate(zip(rows.unbind(),labels.unbind())):
            w=w-row*(torch.dot(w,row)-label)/(radius_sq*(k*len(x)+j+1))
        traj.append(w)
    return torch.stack(traj)


def sample_features(lam,n,trials,generator):
    # La mediana di tre uniformi ha legge Beta(2,2). Traslata e riscalata dà f_r.
    u=torch.rand(trials,n,len(lam),3,dtype=lam.dtype,device=lam.device,generator=generator).median(-1).values
    return (2*u-1)*(5*lam).sqrt()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--output',type=Path)
    opt=parser.parse_args()
    dev=torch.device(opt.device)
    g=torch.Generator(device=dev).manual_seed(41102)
    lam=torch.tensor([.1,.035,.02],dtype=torch.float64,device=dev)
    stats=[]
    for n in (16,64,256,1024):
        # Indipendenti su ogni dataset, ogni riga e ogni coordinata.
        vals=[]
        for _ in range(8):
            x=sample_features(lam,n,128,g);vals.append(n*conditional_risk(x,lam))
        vals=torch.cat(vals)
        stats.append(dict(N=n,trials=len(vals),mean_N_risk=vals.mean().item(),
                          standard_error=(vals.std()/len(vals)**.5).item(),limit=len(lam)/2))
    x=torch.tensor([[.8,.6],[-.8,.6],[.6,.8],[.6,-.8]],dtype=torch.float64,device=dev)
    y=x.new_tensor([.5,-.4,1.1,-.7])
    h=fit(x,y)
    order=torch.rand(1024,4,device=dev,generator=g).argsort(1)
    with torch.no_grad(): w=epoch_trace(x,y,torch.zeros_like(h),order)
    out=dict(device=str(dev),seed=41102,polynomial_schedule='eta_0=1/D^2, b=1, alpha=1',
             empirical_fit=h.tolist(),distance_to_fit={str(k):torch.linalg.vector_norm(w[k]-h).item() for k in (0,1,16,128,1024)},
             iid_continuous=stats)
    data=json.dumps(out,indent=2,allow_nan=False)
    if opt.output:
        opt.output.write_text(data+'\n',encoding='utf-8')
    else:
        print(data)


if __name__=='__main__':
    main()
