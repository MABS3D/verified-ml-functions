"""Verifica di ricerca per l'appendice C. Nessuna dipendenza dal trainer."""
import math
import torch

def params(version, d, rank, layers):
    if min(d,layers)<1 or not layers<=rank or version not in (0,1,2,3):
        raise ValueError("dimensione, rango, profondità o variante non ammessi")
    base=2*d*rank
    if version==0:return base
    return base+(1 if version==1 else d)*layers*(layers+(1 if version==3 else -1))//2

def rank_loss_bound(version,d,r):
    if version==1:return (math.sqrt(d+r)-math.sqrt(d))**2
    if version==2:return (math.sqrt(1+r)-1)**2
    if version==3:return (math.sqrt(1.6+r)-1)**2
    raise ValueError("GRN da uno a tre")

def comparison(eigenvalues, retained, residual_rank):
    """Spectral upper bounds using the PSD eigenvalues of A−I, in descending order."""
    e=eigenvalues
    if e.ndim!=1 or e.numel()<1 or not e.is_floating_point():raise ValueError("spettro non vuoto")
    if not torch.isfinite(e).all() or (e<0).any() or (e[1:]>e[:-1]).any():raise ValueError("spettro PSD decrescente richiesto")
    m,r,d=retained,residual_rank,len(e)
    if not 0<=m<=r<=d or m>=d:raise ValueError("0 ≤ m ≤ r ≤ d, m < d")
    tail=e[m:];a=tail.mean();top=tail[0];c=1/(math.pi*(d+2))
    res=e[r:].square().sum();linear=(tail-a).square().sum()
    nonlinear=linear-c*(top-a).square()
    k=e[-1]/e[0] if e[0].item()>0 else e.new_ones(())
    eta2=k.square()+(1-k).square()*c/d
    return dict(residual=res,scalar=linear,shared=nonlinear,mean=a,top=top,kappa=k,eta2=eta2,
                gain_residual_scalar=res-linear,gain_residual_shared=res-nonlinear)

def build(U,e,retained):
    if U.shape!=(e.numel(),e.numel()) or U.device!=e.device or U.dtype!=e.dtype:raise ValueError("base incompatibile")
    m,d=retained,len(e);v=comparison(e,m,m);a=v["mean"]
    eye=torch.eye(d,device=e.device,dtype=e.dtype)
    tol=120*torch.finfo(e.dtype).eps*d
    if not torch.allclose(U.T@U,eye,atol=tol,rtol=tol):raise ValueError("base non ortogonale")
    M=(U[:,:m]*(e[:m]-a))@U[:,:m].T
    return dict(A=eye+(U*e)@U.T,D=(1+a)*eye,M=M,w=U[:,m]*(math.sqrt(2/math.pi)*(e[m]-a)/(d+2)),risk=v["shared"])
