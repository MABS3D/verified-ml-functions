import torch
from Papers.MIR.pytorch.mir_theory import *
from Papers.MIR.pytorch.mir import softq
def test_schur_minimizer_and_categorical_masks():
    torch.manual_seed(1101);S=torch.randn(7,3,dtype=torch.double);p=torch.randn(7,11,dtype=S.dtype);y=S[:,0].sign()
    r=torch.tensor([.1,.3],dtype=S.dtype);weights=r.new_tensor([.4,.6]);h,q,s0=moments(r,weights);lam,wr,br=.6,.2,.3
    w,b,limit=square_solution(p,S,y,lam,h,q,wr,br);w.requires_grad_();b.requires_grad_();u=p@w;s=S@b
    direct=0
    for rate,wt in zip(r,weights):
        for c in [0,1]:
            for v in [0,1]:
                prob=(1-rate if c else rate)*(1-rate if v else rate)
                direct=direct+wt*prob*(y-c*u-v*s).square().mean()/2
    loss=loss_masked(y,u,s,h,q,s0,lam);torch.testing.assert_close(loss,(y-u-s).square().mean()/2+lam*direct)
    g=torch.autograd.grad(loss+wr*w.square().sum()/(2*len(y))+br*b.square().sum()/2,(w,b))
    assert max(a.abs().max().item() for a in g)<1e-12
    _,b2,_=square_solution(10000*p,S,y,lam,h,q,wr,br);torch.testing.assert_close(b2,limit)
    e,U=torch.linalg.eigh(S.T@S/len(y));mu=U.T@(S.T@y/len(y))
    gs=[key_gain(e,mu,m,wr,br,lam*q) for m in (.1,1,100,10000)]
    assert all(0<a<b for a,b in zip(gs,gs[1:]))
def test_laws_and_zipf_normalizer():
    n,u=torch.tensor([.2,.3],dtype=torch.double),torch.tensor([.2,.4],dtype=torch.double)
    torch.testing.assert_close(softq(n,u,1,2,3,.6,1),quanta(n,u,1,2,3,.6))
    assert (repeated(n,u,0.,1.2,1.3,1,2.,3.,.6,.4)>1).all()
    z=n.new_tensor(1.6449340668482264);assert skill_tail(1.,3,z,.1,2)>skill_tail(1.,4,z,.1,2)
    assert (fitted_billions(n,u)>0).all()
