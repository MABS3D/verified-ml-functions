"""Analytical reference for CompleteP Appendix, arXiv:2505.01618v4."""
import math,torch
def residual(h,w,phi,depth,alpha,bias=0.):return h+depth**(-alpha)*(w@phi(h)+bias)
def backward(g,h,w,dphi,depth,alpha):return g+depth**(-alpha)*dphi(h)*(w.T@g)
def first_sign_update(g,phi_h,eps=0.):
    v=torch.outer(g,phi_h);return v/(v.abs()+eps).clamp_min(torch.finfo(v.dtype).tiny)
def histories(w0,gs,past,current,eta,eps=0.):
    """Terms of (15–17) at a single layer. Past activations already have phi applied."""
    updates=torch.stack([first_sign_update(g,h,eps) for g,h in zip(gs,past)])
    eta=torch.as_tensor(eta,dtype=w0.dtype,device=w0.device).expand(len(gs))
    v=torch.einsum("tij,j->ti",updates,current)/len(current)
    predicted=w0@current+len(current)*(eta[:,None]*v).sum(0)
    return w0+(eta[:,None,None]*updates).sum(0),v,predicted
def layernorm(x,g,b,eps):return (x-x.mean(-1,True))*torch.rsqrt(x.var(-1,correction=0,keepdim=True)+eps)*g+b
def linearization_error(delta,linear):
    den=linear.norm();return (delta-linear).norm()/den if den>0 else den.new_tensor(float("nan"))
def variance_limit(h,sigma,alpha):
    if h<0 or sigma<0:raise ValueError("Nonnegative variance and standard deviation required")
    if h==0 or sigma==0 or alpha>.5:return h
    return h*math.exp(sigma**2/2) if alpha==.5 else math.inf
def log_final_variance(h,sigma,alpha,depth):
    """Log H^L from (10), for comparison with the three limits in (11)."""
    if depth<1 or h<0 or sigma<0:raise ValueError("Positive depth and nonnegative scales required")
    if h==0:return -math.inf
    if sigma==0:return math.log(h)
    # log(1+exp(z)) without overflowing for large depth or negative alpha.
    z=2*math.log(sigma)-math.log(2)-2*alpha*math.log(depth)
    return math.log(h)+depth*(max(z,0)+math.log1p(math.exp(-abs(z))))
def alternate_io(depth,alpha,width,lr,eps):
    return dict(mult=depth**(-alpha),variance=depth**(2*alpha),lr=lr*depth**alpha,epsilon=eps*depth**(-alpha)/width)
def batch_fit(flops):return max(32,.7857*flops**.1527-306.8)
def flop_savings(dmu,dc,b):return 1-(1-(dmu-dc))**(-1/b)
