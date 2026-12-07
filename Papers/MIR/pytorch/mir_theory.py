"""MIR scaling laws and context-specific feature model of Appendix C, arXiv:2606.06888v2."""
import torch
import torch.nn.functional as F
def chin(n,u,e,a,b,alpha,beta):return e+a*n**(-alpha)+b*u**(-beta)
def quanta(n,u,e,a,b,alpha):return e+(a/n+b*u**(-1/(1+alpha)))**alpha
def repeated(n,u,rd,rd_star,rn_star,e,a,b,alpha,beta):
    opt=(alpha*a/(beta*b))**(1/alpha)*u**(beta/alpha);un=torch.minimum(n,opt)
    eff=lambda x,r,s:x*(1-s*torch.expm1(-torch.as_tensor(r,device=x.device,dtype=x.dtype)/s))
    return chin(eff(un,n/un-1,rn_star),eff(u,rd,rd_star),e,a,b,alpha,beta)
def fitted_billions(n,u):return .30565+(39.2962*n**(-.79608)+92.4362*u**(-.69676))**.17906
def skill_tail(alpha,n,z,a,b):
    if alpha<=0 or n<0 or z<=0:raise ValueError("Invalid Zipf parameters")
    k=torch.arange(1,n+1,device=z.device,dtype=z.dtype)
    return a+(b-a)*(1-k.pow(-1-alpha).sum()/z)
def data_skills(u,z,tau,alpha):return (u/(z*tau))**(1/(1+alpha))
def moments(rates,weights):
    if (rates<0).any() or (rates>1).any() or (weights<0).any() or not torch.isclose(weights.sum(),weights.new_tensor(1.)):raise ValueError("Invalid mask-rate distribution")
    return (weights*(1-rates).square()).sum(),(weights*rates*(1-rates)).sum(),(weights*rates.square()).sum()
def loss_masked(y,u,s,h,q,s0,lam,kind="sq"):
    loss=(lambda z:(y-z).square()/2) if kind=="sq" else (lambda z:F.softplus(-y*z))
    return ((1+lam*h)*loss(u+s)+lam*q*(loss(u)+loss(s))+lam*s0*loss(torch.zeros_like(u))).mean()
def square_solution(phi,S,y,lam,h,q,rhow,rhob):
    n,d=S.shape;G=phi@phi.T;I=torch.eye(n,device=phi.device,dtype=phi.dtype);Id=torch.eye(d,device=S.device,dtype=S.dtype)
    cov=S.T@S/n;mu=S.T@y/n;alpha=1+lam*h;beta=lam*q;delta=alpha+beta
    # (delta I + rho_w G^{-1})^{-1} = (delta G+rho_w I)^{-1} G for full row rank.
    M=torch.linalg.solve(delta*G+rhow*I,G)
    b=torch.linalg.solve(rhob*Id+delta*cov-alpha**2*(S.T@M@S)/n,delta*mu-alpha*delta*(S.T@M@y)/n)
    u=M@(delta*y-alpha*S@b)
    w=phi.T@torch.linalg.solve(G,u)
    limit=beta*torch.linalg.solve(rhob*Id+(delta-alpha**2/delta)*cov,mu)
    return w,b,limit
def logistic_limit(S,y,beta,rhob,b):
    return beta*F.softplus(-y*(S@b)).mean()+.5*rhob*b.square().sum()
def key_gain(eigen,mu,m,rhow,rhob,beta):
    keep=eigen>0;e,mu=eigen[keep],mu[keep]
    t=rhow/(m+rhow)*e/rhob;k=beta*e/rhob
    return (mu.square()/e*((1+t).pow(-2)-(1+t+k).pow(-2))).sum()
def alignment_lower(mean, bound, n):
    """Corollary C.7 for independent signed features with the same nonzero mean."""
    if n < 1 or bound <= 0 or mean.ndim != 1 or not mean.is_floating_point():
        raise ValueError("A positive sample size, bound and a floating vector are required")
    norm2=mean.square().sum()
    if not torch.isfinite(norm2) or norm2 <= 0 or torch.linalg.vector_norm(mean) > bound*(1+4*torch.finfo(mean.dtype).eps):
        raise ValueError("The population mean must be nonzero and respect the feature bound")
    return -torch.expm1(-n*norm2/(2*bound**2))
