"""Exact noise-free categorical risk (I.1) and the exponential surrogate minimum (G.9)."""
import torch
def categorical_risk(p, scale, eta, k, n):
    if p.ndim!=1 or p.shape != scale.shape or k<0 or n<0 or (p<0).any() or (scale<0).any() or not torch.isclose(p.sum(),p.new_tensor(1.)):
        raise ValueError("A probability vector and matching squared feature magnitudes are required")
    if k==0 or n==0: return (p*scale).sum()/2
    z=scale*eta
    # log |1-z| with a separate polynomial branch at z=1, including its zero derivative.
    zero=z==1
    logabs=torch.log1p(torch.where(z<=1,-z,z-2).masked_fill(zero,0))
    delta=torch.expm1((2*k)*logabs).masked_fill(zero,-1)
    change=p*delta
    edge=change<=-1
    stable=torch.exp(n*torch.log1p(change.masked_fill(edge,0)))
    exact=(1-p+p*(1-z).pow(2*k)).masked_fill(~edge,1).pow(n)
    return (p*scale*torch.where(edge,exact,stable)).sum()/2

def proxy(theta2,lmin,noise_trace,t,eta,offset=0):
    return theta2*lmin/2*torch.exp(-2*lmin*t*eta)+noise_trace*eta/4+offset

def optimal_proxy_step(theta2,lmin,noise_trace,t):
    """Unconstrained minimizer. An interval-constrained solution is clipped to its endpoints."""
    if min(float(theta2),float(lmin),float(noise_trace),float(t))<=0:raise ValueError("Positive surrogate parameters are required")
    return torch.log(4*theta2*lmin.square()*t/noise_trace)/(2*lmin*t)
