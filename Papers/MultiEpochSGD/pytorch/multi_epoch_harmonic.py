"""Rischio dell'ultima iterata SGD, con dati freschi e densità di K.1.

Le coordinate sono indipendenti, con densità 3(1-(x/r)^2)/(4r) su [-r,r].
Le etichette hanno rumore Rademacher indipendente di varianza uno.
"""
import argparse
import json
from pathlib import Path
import torch


def eigenvalues(d,device='cpu'):
    if type(d) is not int or d<2:
        raise ValueError('la famiglia di controesempi richiede d intero almeno due')
    x=torch.full((d,),1/(10*d),device=device,dtype=torch.float64)
    x[0]=.1
    return x


def last_risk(lam,initial,gain,n):
    """E[R] esatto. initial è w_0-w*, eta_t=gain/(1+t*lambda_min)."""
    if type(n) is not int or n<0 or lam.ndim!=1 or not lam.numel() or initial.shape!=lam.shape or gain.ndim!=0:
        raise ValueError('forme o numero di passi incompatibili')
    if any(t.device!=lam.device or t.dtype!=torch.float64 for t in (lam,initial,gain)):
        raise ValueError('sono richiesti tensori FP64 sullo stesso dispositivo')
    if not ((lam>0).all() and torch.isfinite(lam).all() and torch.isfinite(initial).all() and 0<gain<=1 and 5*lam.sum()<=1+3e-15):
        raise ValueError('il riferimento richiede feature nella palla unitaria e un passo in (0,1]')
    m=initial.square()
    mu=lam.amin()
    for t in range(n):
        eta=gain/(1+t*mu)
        m=(1-2*eta*lam)*m+eta.square()*(lam*torch.dot(lam,m)+(8/7)*lam.square()*m+lam)
    return torch.dot(lam,m)/2


def quadrature(d,device='cpu'):
    """Regola positiva esatta fino al grado cinque per ciascuna coordinata."""
    lam=eigenvalues(d,device)
    node=lam.new_tensor([-(3/7)**.5,0.,(3/7)**.5])
    mass=lam.new_tensor([7/30,8/15,7/30])
    grid=torch.cartesian_prod(*[torch.arange(3,device=device) for _ in range(d)])
    x=(node[grid]*(5*lam).sqrt()).repeat_interleave(2,dim=0)
    z=lam.new_tensor([-1.,1.]).repeat(grid.shape[0])
    p=(mass[grid].prod(-1)/2).repeat_interleave(2)
    return x,z,p


def grouped(d,n):
    """Due classi di autovalori, calcolo scalare con memoria costante e w*=0."""
    if type(d) is not int or d<2 or type(n) is not int or n<0:
        raise ValueError('richiesti d>=2 e N>=0 interi')
    f,s=.1,1/(10*d)
    a=b=0.
    for t in range(n):
        h=1/(1+s*t)
        tr=f*a+(d-1)*s*b
        a,b=((1-2*h*f)*a+h*h*(f*tr+(8/7)*f*f*a+f),
             (1-2*h*s)*b+h*h*(s*tr+(8/7)*s*s*b+s))
    return (f*a+(d-1)*s*b)/2


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n',type=int,default=200000)
    parser.add_argument('--output',type=Path)
    opt=parser.parse_args()
    out=[]
    for d in (4,8,32,128):
        r=grouped(d,opt.n)
        out.append(dict(d=d,kappa=d,N=opt.n,risk=r,N_risk=opt.n*r,
                        fraction_of_d_kappa=opt.n*r/d**2,proved_eventual_upper=3*(2*d-1)))
    data=json.dumps(out,indent=2,allow_nan=False)
    if opt.output:
        opt.output.write_text(data+'\n',encoding='utf-8')
    else:
        print(data)


if __name__=='__main__':
    main()
