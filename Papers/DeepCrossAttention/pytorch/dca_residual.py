"""Numerical construction of the (possibly singular) residual class in Theorem 4.1."""
import math,torch

def residual_factors(P,budgets,*,atol=None):
    """Newest first. Return I+updates, respecting each separate bound on the update rank.

    This is a finite-dimensional diagnostic in float64. It raises on unresolved
    numerical rank or an unstable peel instead of claiming an exact factorization.
    """
    if P.ndim!=2 or P.size(0)!=P.size(1) or not P.is_floating_point() or any(type(r)!=int or r<0 for r in budgets):
        raise ValueError("A square real matrix and nonnegative integer layer budgets are required")
    f=P.double();d=f.size(0);I=torch.eye(d,device=f.device,dtype=f.dtype)
    tol=atol if atol is not None else 128*torch.finfo(f.dtype).eps*max(1,d)*max(1.,f.norm().item())
    if not math.isfinite(tol) or tol<=0:raise ValueError("Positive finite tolerance required")
    parts=[]
    def rank(A):return int((torch.linalg.svdvals(A)>tol).sum())
    n=rank(f-I)
    if n>sum(budgets):raise ValueError("Collective rank exceeds the layer budgets")
    while n:
        _,_,vh=torch.linalg.svd(f-I);normal=vh[:n].T
        projected=normal.T@f
        # The quotient by the fixed space has these orthonormal coordinates.
        magn=projected.norm(dim=0)
        if magn.max().item()>tol:
            j=int(magn.argmax());x=I[:,j];y=f@x
            u=normal@(normal.T@x);v=normal@(normal.T@y)
            l=u/u.norm()+torch.where(u@v>=0,1.,-1.)*v/v.norm();l=l/(l@x)
            denom=l@y
            if abs(denom.item())<=tol:raise ArithmeticError("Unresolved quotient pivot")
            t=I+torch.outer(y-x,l)
            g=f-torch.outer(f@y-y,l/denom)
        else:
            j=int((I-f).norm(dim=0).argmax());x=I[:,j]-f[:,j]
            l=normal@(normal.T@x);l=l/(l@x);one=torch.outer(x,l)
            t=I-one;g=f+one
        n1=rank(g-I)
        if n1>=n or not torch.allclose(g@t,f,rtol=16*tol,atol=16*tol):
            raise ArithmeticError("Numerical tolerance does not resolve a decreasing-rank factor")
        parts.append(t);f=g;n=n1
    seq=list(reversed(parts));i=0;grouped=[]
    for r in budgets:
        z=I.clone()
        for t in seq[i:i+r]:z=z@t
        grouped.append(z);i+=r
    out=I
    for t in grouped:out=out@t
    if not torch.allclose(out,P.double(),rtol=50*tol,atol=50*tol):
        raise ArithmeticError("Final product differs from the target")
    return grouped
