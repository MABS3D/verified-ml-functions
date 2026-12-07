"""Verifica della media di coda nella regressione gaussiana del paper 28."""
import math
import torch

def window_envelope(eigen,initial,rates,sig2,first,count):
    """Impulse responses accumulated backwards in O(d H), independent of the full covariance oracle."""
    h=first+count
    if first<0 or count<1 or h>len(rates) or eigen.ndim!=1 or initial.shape!=eigen.shape or rates.ndim!=1:
        raise ValueError("dimensioni o finestra incompatibili")
    if eigen.dtype!=torch.double or rates.dtype!=torch.double or initial.dtype!=torch.double:raise ValueError("oracolo FP64")
    if sig2<0 or (eigen<0).any() or (initial<0).any() or (rates<0).any() or (rates*eigen.sum()>.5+1e-14).any() or eigen@initial>sig2+1e-14:
        raise ValueError("richieste traccia stabile, energia iniziale limitata e varianza non negativa")
    mass=torch.zeros_like(eigen);var=mass.clone()
    for t in range(h-1,-1,-1):
        var=var+(eigen*rates[t]*mass/count).square()
        mass=(1. if t>=first else 0.)+(1-rates[t]*eigen)*mass
    return .5*eigen*initial*(mass/count).square(),.5*7*sig2*var

def theorem_one(eigen,initial,eta,gamma,N,sig2):
    if not 0<gamma<=.5 or N<2 or eta<=0:raise ValueError("ipotesi sul tasso o sulla finestra")
    rates=eta*torch.arange(1,2*N+1,device=eigen.device,dtype=eigen.dtype).pow(-gamma)
    bias,var=window_envelope(eigen,initial,rates,sig2,N,N)
    c=1/(1-2*gamma) if gamma<.5 else 1+math.log(N)
    head=eta*eigen*(N**(1-gamma))>=math.log(N)
    bb=.5*eigen*initial*torch.where(head,eigen.new_tensor(1.)/N,eigen.new_tensor(1.))
    small=2*eigen.square()*eta**2*c*N**(1-2*gamma)
    vb=.5*7*sig2*torch.where(head,(4*c+32)/N,small)
    return dict(bias=bias,variance=var,bias_bound=bb,variance_bound=vb,head=head,rates=rates)

def power_tail(k,p):
    if k<1 or p<=1:raise ValueError("richiesti k ≥ 1, p > 1")
    return k**(1-p)/(p-1)

def power_head(L,a,eta,gamma,N):
    if N<2 or min(L,a,eta)<=0:raise ValueError('parametri non positivi')
    root=(eta*L*N**(1-gamma)/math.log(N))**(1/a)
    k=max(0,math.floor(root))
    def inside(i):return eta*L*i**(-a)*N**(1-gamma)>=math.log(N)
    while k and not inside(k):k-=1
    while inside(k+1):k+=1
    return k

def balanced_exponent(a,b,gamma):
    if not 1<a<b<=2*a:raise ValueError('richiesto 1 < a < b ≤ 2a')
    u=(1-gamma)/a
    return min((b-1)*u,1-u)
