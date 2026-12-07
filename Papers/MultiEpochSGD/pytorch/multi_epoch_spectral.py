"""Controlli per i lemmi 4.1/J.4, I.1, J.7 e i regimi del teorema 5.1."""
import math
import torch

def gaussian_fluctuation(eta):
    # Three-node Gaussian quadrature, exact through degree five.
    x=eta.new_tensor([-math.sqrt(3),0.,math.sqrt(3)]);p=eta.new_tensor([1/6,2/3,1/6])
    A=1-eta*x.square();return (p*(A-p@A).square()).sum()

def probabilities(p,u,steps,n):
    if (p<0).any() or (p>1).any() or (u<0).any() or (u>1).any() or min(steps,n)<0:raise ValueError("parametri non ammessi")
    if n==0 or steps==0:return torch.ones_like(p),torch.zeros_like(p),torch.ones_like(p)
    hit=-torch.expm1(steps*torch.log1p(-u))
    exact=torch.exp(n*torch.log1p(-p*hit))
    small=torch.minimum(torch.ones_like(u),steps*u)
    lower=torch.where(p<=.5,torch.exp(-2*n*p*small),0.)
    upper=torch.exp(-n*p/2)+torch.exp(-n*p*steps*u/2)
    return exact,lower,upper

def power_law_bounds(d,k,n,q,b,eta=1.,*,device=None):
    if min(d,k,n)<1 or q<=1 or b<=0 or not 0<eta<=1:raise ValueError("ipotesi del teorema 5.1")
    x=torch.arange(1,d+1,device=device,dtype=torch.double);a=q+b;c=1/float(x.pow(-q).sum())
    R=min((n*c/2)**(1/q),(n*c*k*eta)**(1/a),d/2)
    m=int(R)
    if m<2:raise ValueError("la stima esplicita richiede almeno quattro modi")
    B=min(n*c/m**q,n*c*2*k*eta/m**a)
    prob=c*x.pow(-q);L=x.pow(-b);prob0,_,_=probabilities(prob,eta*L,2*k,n)
    risk=float((prob*L*prob0).sum()/2)
    return dict(risk=risk,m=m,B=B,c=c,eta=eta,
       lower=c/2*2**(-a)*math.exp(-2*B)*m**(1-a),
       upper=c/2*((a/q)**(a/q)+1+2/(a-1))*m**(1-a))

def integral_kernel_bounds(a,p,X,m,d):
    if a<=0 or p<=1 or m<1 or d<2*m or X<m**a:raise ValueError("scala non compresa nei limiti")
    x=torch.arange(1,d+1,dtype=torch.double)
    return (2**(-p)*math.exp(-X/m**a)*m**(1-p),
            float((x.pow(-p)*torch.exp(-X/x.pow(a))).sum()),
            ((p/a)**(p/a)+1/(p-1))*m**(1-p))
