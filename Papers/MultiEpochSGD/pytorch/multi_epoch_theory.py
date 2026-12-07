"""Spectral surrogate in Appendix G, arXiv:2511.13421v2. Not an LLM scaling theorem."""
import torch
def risk_terms(eigen,initial_error,noise_variance,eta,k,n):
    if k<1 or n<1 or (eigen<=0).any() or eta<=0 or (eta*eigen>=1).any():raise ValueError("Require positive definite covariance and 0 < eta*lambda_i < 1")
    if eigen.shape!=initial_error.shape:raise ValueError("Coordinates must use the covariance eigenbasis")
    logq=torch.log1p(-eta*eigen);t=k*n
    a=(n*logq).exp();one_minus_z=-(t*logq).expm1()
    a_minus_z=a*(-((t-n)*logq).expm1())
    bias=.5*(eigen*initial_error.square()*(2*t*logq).exp()).sum()
    cross=noise_variance/n*(one_minus_z*a_minus_z/(1+a)).sum()
    within=eta*noise_variance/2*(eigen*(-(2*t*logq).expm1())/(2-eta*eigen)).sum()
    return torch.stack((bias,cross,within))
def mean_pair(h,eta,left,right):
    q=torch.eye(len(h),device=h.device,dtype=h.dtype)-eta*h
    return torch.linalg.matrix_power(q,left)@h@torch.linalg.matrix_power(q,right).mT
def categorical_spectrum(d,a,b,kind="power",device=None,dtype=torch.float64):
    i=torch.arange(1,d+1,device=device,dtype=dtype)
    if kind=="power" and a-b>1 and b>0:mass,scale=i.pow(-(a-b)),i.pow(-b)
    elif kind=="log" and a>1 and b>0:mass,scale=i.pow(-a)*torch.log1p(i).pow(b),torch.log1p(i).pow(-b)
    else:raise ValueError("Violation of spectral assumptions")
    prob=mass/mass.sum();return prob,scale,prob*scale
def leading_terms(k,n,noise,tr,lmin,d):
    k,n=torch.broadcast_tensors(torch.as_tensor(k,dtype=torch.float64),torch.as_tensor(n,dtype=torch.float64))
    t=k*n
    return {"low_risk":noise*tr/(8*lmin)*t.log()/t,"high_risk":noise*d/(2*n),"low_reuse":k,"high_reuse":tr/(4*lmin*d)*n.log()}
def spectral_rates(k,n,a,b,kind="power"):
    if not ((kind=="power" and a-b>1 and b>0) or (kind=="log" and a>1 and b>0)):raise ValueError("Invalid spectral family")
    n=torch.as_tensor(n,dtype=torch.float64);k=torch.as_tensor(k,device=n.device,dtype=n.dtype)
    t=n.pow(b/(a-b)) if kind=="power" else n.log().pow(b)
    return (k*n).pow(-(a-1)/a),(t*n).pow(-(a-1)/a),k,t
def lr_polynomial(t,eta0,b,alpha):
    if not (eta0>0 and b>0 and .5<=alpha<=1):raise ValueError("Schedule outside class Gamma")
    return eta0/(1+b*t**alpha)
