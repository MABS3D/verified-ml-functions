"""Limite a orizzonte finito del corollario 1. I quattro contributi sono tracciabili con autograd."""
import math
import torch


def finite_terms(energy, variance, tau, lower_scale, upper_scale, source_scale, a, b, burn, length, k):
    """Quattro termini di sourceBound. Il chiamante verifica gli inviluppi su spettro e segnale."""
    xs=(energy,variance,tau,lower_scale,upper_scale,source_scale)
    if any(x.ndim or x.device!=energy.device or x.dtype!=torch.double for x in xs):
        raise ValueError("attesi sei tensori scalari FP64 sullo stesso dispositivo")
    if min(burn,k)<1 or length<2 or not 1<a<b<=2*a:
        raise ValueError("ipotesi sui due esponenti o sulle lunghezze violate")
    if not (0<=energy<=variance and 0<lower_scale<=upper_scale and tau>0 and source_scale>=0):
        raise ValueError("scale non ammissibili")
    gamma=1-a/b
    if k**a*math.log(length) > float((tau*lower_scale).detach())*burn**(1-gamma)*(1+2e-15):
        raise ValueError("il prefisso oltrepassa la soglia dell'appendice")
    def c(t):
        return 1/(1-2*gamma) if gamma<.5 else 1+math.log(t)
    h=burn+length
    head=4*c(burn)/burn+h*(2*h/burn)**2/length**2
    tail=tau.square()*c(h)*h**(1-2*gamma)
    return torch.stack((energy/length,7*variance*k*head,source_scale*k**(1-b)/(b-1),
                        7*variance*tail*upper_scale.square()*k**(1-2*a)/(2*a-1)))/2


def rate(a,b,n):
    if not 1<a<b<=2*a or n<2:
        raise ValueError("richiesti 1<a<b≤2a e N≥2")
    return n**(1/b-1)*math.log(n)**(2*a)


def prefix(b,n):
    if b<=1 or n<=1:
        raise ValueError("richiesti b>1 e N≥2")
    return math.floor(n**(1/b)/math.log(n))
