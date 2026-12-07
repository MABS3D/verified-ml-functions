"""Ricorrenza esatta e maggiorazioni del lemma K.3. La somma viene calcolata in FP64."""
import torch

def bounds(b,alpha,beta,A,initial,k,*,device=None):
    if b<=0 or alpha<=0 or beta<alpha or A<0 or initial<0 or not isinstance(k,int) or k<1:raise ValueError("ipotesi del lemma K.3")
    s=b+torch.arange(1,k+1,device=device,dtype=torch.float64)
    factors=torch.exp(-alpha/s);source=A/s.pow(beta+1)
    xi=s.new_tensor(initial)
    for m,c in zip(factors,source):xi=m*xi+c
    harmonic=(1/s).sum()
    homogeneous=torch.exp(-alpha*harmonic)*initial
    c=s.new_tensor(alpha/(b+1)).exp()*A
    explicit=homogeneous+c/(b+k+1)**alpha*s.pow(alpha-beta-1).sum()
    printed=homogeneous+c/(b+k)**alpha*s.pow(alpha-beta-1).sum()
    coarse=((b+1)/(b+k))**alpha*initial+c*(1+1/(beta-alpha))/(b+k)**alpha if alpha<beta else None
    return xi,explicit,printed,coarse
