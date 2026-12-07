"""Numerical checks of Anytime appendix A. A finite truncation cannot alone certify an infinite sum."""
import torch
from Papers.AnytimePretraining.pytorch.anytime import moment

def exponential_envelope(eigen,initial,rates,sigma2,*,trace=None,initial_energy=None):
    """Eqs. (6)–(7) under E0 <= sigma². A full-spectrum trace and E0 may be supplied."""
    if eigen.ndim!=1 or initial.shape!=eigen.shape or rates.ndim!=1 or (eigen<0).any() or (initial<0).any() or (rates<0).any() or sigma2<0:
        raise ValueError("Nonnegative spectrum, moments, rates and variance required")
    tr=eigen.sum() if trace is None else torch.as_tensor(trace,device=eigen.device,dtype=eigen.dtype)
    e0=eigen@initial if initial_energy is None else torch.as_tensor(initial_energy,device=eigen.device,dtype=eigen.dtype)
    tol=16*torch.finfo(eigen.dtype).eps
    if tr+tol<eigen.sum() or e0+tol<eigen@initial or e0>sigma2+tol or (rates*tr>.5+tol).any():
        raise ValueError("Lemma 2 requires rate times full trace <= 1/2 and the factor 7 requires E0 <= sigma²")
    b=initial;v=torch.zeros_like(b);bs=[b];vs=[v]
    for r in rates:
        d=(-2*r*eigen).exp();b=d*b;v=d*v+7*sigma2*r.square()*eigen
        bs.append(b);vs.append(v)
    return torch.stack(bs),torch.stack(vs)

def power_increment_bounds(i,j,a):
    if not 0<a<=.5 or (j<=0).any() or (i<j).any():raise ValueError("Require 0 < j <= i and 0 < alpha <= 1/2")
    delta=i-j
    return .5*i.pow(-a)*delta,i.pow(1-a)-j.pow(1-a),j.pow(-a)*delta
