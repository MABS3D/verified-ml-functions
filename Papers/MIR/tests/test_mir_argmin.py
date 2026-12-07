import math
import torch
import torch.nn.functional as F
from Papers.MIR.pytorch.mir_argmin import fit,weak_mask,key_delta
from Papers.MIR.pytorch.mir_theory import key_gain

def test_full_rotated_gram_logistic_and_independent_gradients():
    g=torch.Generator().manual_seed(452);D=torch.double;n,d=7,4
    S=torch.randn(n,d,generator=g,dtype=D);y=torch.sign(S[:,0]-.2*S[:,1]);X=torch.randn(n,n,dtype=D,generator=g)
    base=X@X.T+torch.eye(n,dtype=D)
    beta,rho=.28,.72
    limit=fit(S,y,beta,rho)["b"];assert limit.norm()>0
    err=[];clean=[]
    for scale in [1.,80.,6000.,3e6]:
        G=base*scale;out=fit(S,y,beta,rho,alpha=1.3,gram=G);b=out["b"].requires_grad_();u=out["u"].requires_grad_()
        loss=1.3*F.softplus(-y*(u+S@b)).mean()+beta*(F.softplus(-y*u).mean()+F.softplus(-y*(S@b)).mean())+.5*rho*b.square().sum()+u@torch.linalg.solve(G,u)/(2*n)
        du,db=torch.autograd.grad(loss,(u,b));assert max(du.abs().max().item(),db.abs().max().item())<=5e-12
        err.append((b.detach()-limit).norm().item());clean.append(fit(S,y,0.,rho,gram=G)["b"].norm().item())
    assert err[-1]<err[0]*2e-4 and clean[-1]<clean[0]*2e-4

def test_weak_mask_validation_and_kernel_strict_growth():
    S=torch.tensor([[1.,.4],[-1.,.2],[.6,1.],[-.65,-.5]],dtype=torch.double)
    y=torch.tensor([1.,-1.,1.,-1.],dtype=torch.double);mean=(S*y[:,None]).mean(0)
    b=fit(S,y,.025,1.)["b"];q=weak_mask(S,y,.025,1.,mean,b)
    assert q["sufficient"] and q["remainder"]<=q["bound"]
    assert F.softplus(-y*(S@b)).mean()<=q["upper_validation"]<math.log(2)
    e=torch.tensor([0.,.03,.15,2.],dtype=torch.double);mu=torch.tensor([0.,.1,-.15,.42],dtype=torch.double)
    vals=[]
    for m in [0.,1.,5.,190.,1e8]:
        v=key_delta(e,mu,m,.3,1.6,.34);vals.append(v.item())
        torch.testing.assert_close(v,key_gain(e,mu,m,1.6,.3,.34))
    assert all(b>a for a,b in zip(vals,vals[1:]))
    E=e[1:];k=.34*E/.3
    lim=(mu[1:].square()/E*k*(k+2)/(1+k).square()).sum()
    torch.testing.assert_close(torch.tensor(vals[-1],dtype=torch.double),lim,rtol=3e-7,atol=1e-10)
