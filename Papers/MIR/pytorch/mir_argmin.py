"""Oracolo numerico indipendente per C.4/C.6/C.8. Usa le coordinate firmate Y_i u_i."""
import math
import torch
import torch.nn.functional as F

def fit(S,y,beta,rho,*,gram=None,alpha=1.,rho_w=1.,tol=2e-12):
    if S.dtype!=torch.double or S.ndim!=2 or len(S)==0 or y.shape!=(len(S),) or not (y.abs()==1).all():
        raise ValueError("campioni FP64 non vuoti con etichette ±1")
    if min(beta,alpha)<0 or min(rho,rho_w)<=0:raise ValueError("coefficienti non validi")
    n,d=S.shape;W=y[:,None]*S
    eye=lambda k:torch.eye(k,device=S.device,dtype=S.dtype)
    if gram is not None:
        if gram.shape!=(n,n) or not torch.allclose(gram,gram.T):raise ValueError("Gram simmetrica richiesta")
        G=y[:,None]*gram*y[None,:]
        Q=rho_w/n*torch.cholesky_inverse(torch.linalg.cholesky(G))
        def objective(x):
            v,b=x[:n],x[n:];w=W@b
            return (alpha*F.softplus(-v-w).mean()+beta*(F.softplus(-v).mean()+F.softplus(-w).mean())+
                    .5*torch.dot(v,Q@v)+.5*rho*b.square().sum())
        def deriv(x):
            v,b=x[:n],x[n:];w=W@b
            p,q,r=torch.sigmoid(-v-w),torch.sigmoid(-v),torch.sigmoid(-w)
            f,k,l=alpha*p*(1-p)/n,beta*q*(1-q)/n,beta*r*(1-r)/n
            grad=torch.cat((-(alpha*p+beta*q)/n+Q@v,-W.T@(alpha*p+beta*r)/n+rho*b))
            A=Q+torch.diag(f+k);B=f[:,None]*W;D=W.T@((f+l)[:,None]*W)+rho*eye(d)
            return grad,torch.cat((torch.cat((A,B),1),torch.cat((B.T,D),1)),0)
        x=S.new_zeros(n+d)
    else:
        def objective(x):return beta*F.softplus(-(W@x)).mean()+.5*rho*x.square().sum()
        def deriv(x):
            p=torch.sigmoid(-(W@x))
            return -beta*(W.T@p)/n+rho*x,W.T@((beta*p*(1-p)/n)[:,None]*W)+rho*eye(d)
        x=S.new_zeros(d)
    for it in range(120):
        g,H=deriv(x)
        if g.abs().max().item()<=tol:break
        step=torch.linalg.solve(H,g);step_size=1.;old=objective(x);descent=g@step
        while step_size>2**-38 and objective(x-step_size*step)>old-1e-4*step_size*descent+8*torch.finfo(x.dtype).eps:
            step_size*=.5
        x=x-step_size*step
    else:raise ArithmeticError("Newton non convergente")
    return dict(b=x[-d:],u=None if gram is None else y*x[:n],loss=objective(x),gradient=g.norm(),iterations=it)

def weak_mask(S,y,beta,rho,mean,b):
    W=y[:,None]*S;B=W.norm(dim=1).max();a=W.mean(0)@mean;t=beta/rho
    return dict(alignment=b@mean,remainder=(b@mean-t*a/2).abs(),
                bound=t*B.square()*b.norm()*mean.norm()/4,
                sufficient=(t*(B.pow(3)*mean.norm()+B.pow(4))<2*a).item(),
                upper_validation=math.log(2)-b@mean/2+B.square()*b.square().sum()/8)

def key_delta(e,mu,m,rho,rho_w,beta):
    if not ((e>=0).all() and (mu[e==0]==0).all() and min(rho,rho_w,beta)>0 and m>=0):raise ValueError("spettro o scala non validi")
    t=rho_w/(m+rho_w)
    def risk(v):
        b=v*mu/(rho+v*e)
        return 1+(e*b.square()-2*mu*b).sum()
    return risk(t)-risk(t+beta)
