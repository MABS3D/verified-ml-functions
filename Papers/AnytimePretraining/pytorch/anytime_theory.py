"""Gaussian least squares, arXiv:2602.03702. Eigenvalues are in decreasing order."""
import torch
from Papers.AnytimePretraining.pytorch.anytime import moment
def trajectory(l,w,eta,sigma2):
    if (l<0).any() or (eta<=0).any() or sigma2<0 or l.shape!=w.shape:raise ValueError("Invalid Gaussian model")
    m=w.square();out=[m]
    for e in eta:m=moment(l,m,e,sigma2);out.append(m)
    return torch.stack(out)
def averaged_risk(l,w,eta,sigma2,first,count):
    """Exact excess risk of a uniform average of Gaussian online-SGD iterates first..first+count-1."""
    if first<0 or count<1 or first+count>len(eta)+1:raise ValueError("Invalid averaging window")
    m=trajectory(l,w,eta,sigma2);acc=l.new_zeros(())
    for i in range(first,first+count):
        prod=torch.ones_like(l);acc=acc+l.dot(m[i])
        for j in range(i+1,first+count):
            prod=prod*(1-eta[j-1]*l);acc=acc+2*l.dot(m[i]*prod)
    return acc/(2*count**2)
def bound_terms(l,w,eta,gamma,N,sigma2):
    if N<2 or eta<=0 or not 0<gamma<=.5 or (l[:-1]<l[1:]).any():raise ValueError("Sort eigenvalues decreasingly and respect the theorem's domain")
    n=l.new_tensor(float(N));cut=n.log()/(eta*n.pow(1-gamma));big=l>=cut;t=l[~big]
    return torch.stack(((l[big]*w[big].square()).sum()/n,(t*w[~big].square()).sum(),big.sum()*sigma2/n,
             sigma2*(eta**2*t.square()*n.pow(1-2*gamma)+eta*t*n.pow(-gamma)).sum()))
def bias_variance_upper(t,l,m0,eta,gamma,noise_scale):
    n=torch.arange(1,t+1,device=l.device,dtype=l.dtype)[:,None]
    bias=(-2*eta*l*t**(1-gamma)).exp()*m0
    var=eta**2*noise_scale*l*(n.pow(-2*gamma)*(-2*eta*l*(t**(1-gamma)-n.pow(1-gamma))).exp()).sum(0)
    return bias,var
def shifted_rate(t,peak,offset):
    if offset<=0 or peak<=0:raise ValueError("Positive offset and peak required")
    return peak*(offset/(t+offset))**.5
