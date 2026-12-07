"""Controlli FP64 dei lemmi G.4, G.10 e K.4 per regressione con riuso."""
import torch

def normalized_spectral(lam,weights,eta,t):
    if lam.ndim!=1 or lam.shape!=weights.shape or lam.numel()==0 or t<0 or (lam<0).any() or eta<0 or (eta*lam>=1).any():
        raise ValueError("spettro o passo fuori dal dominio")
    return (weights*torch.exp(2*t*(torch.log1p(-eta*lam)+eta*lam.min()))).sum()

def transfer_grid(true,model,epsilon):
    if not (true.ndim==1 and true.numel() and true.shape==model.shape and (true>0).all() and (model>0).all() and 0<=epsilon<1):
        raise ValueError("rischi positivi e griglia non vuota richiesti")
    if not (((1-epsilon)*model<=true).all() and (true<=(1+epsilon)*model).all()):raise ValueError("inviluppo relativo non uniforme")
    return true[model.argmin()]/true.min(),(1+epsilon)/(1-epsilon)

def sublevel_bounds(X,truth,noise,w):
    if X.ndim!=2 or len(X)==0:raise ValueError("campione vuoto o non matriciale")
    y=X@truth+noise;H=X.T@X/len(X);hat=torch.linalg.solve(H,X.T@y/len(X))
    mu=torch.linalg.eigvalsh(H).min();D=torch.linalg.vector_norm(X,dim=1).max()
    obj=lambda u:((X@u-y)**2).mean()/2
    if mu<=0 or obj(w)>obj(torch.zeros_like(w))+1e-12:raise ValueError("Hessiana o livello non ammissibile")
    grad=(torch.abs(X@w-y)*torch.linalg.vector_norm(X,dim=1)).max()
    fixed=D*noise.abs().max()+D**2*((hat-truth).norm()+D/mu.sqrt()*hat.norm())
    printed=D*noise.abs().max()+D**2*((hat-truth).norm()+D/(2*mu).sqrt()*hat.norm())
    return grad,fixed,printed
