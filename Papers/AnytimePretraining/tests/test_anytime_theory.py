import itertools,math,torch
from Papers.AnytimePretraining.pytorch.anytime_theory import *
def test_exact_tail_against_gaussian_quadrature():
    rates=torch.tensor([.17,.11,.08],dtype=torch.double);w=rates.new_tensor([.7]);l=torch.ones_like(w)
    # Three-node Gaussian quadrature integrates all marginal terms up to degree five.
    law=[(x,z,q*.5) for x,q in [(0,2/3),(-math.sqrt(3),1/6),(math.sqrt(3),1/6)] for z in (-1,1)]
    gold=0.
    for seq in itertools.product(law,repeat=3):
        v=.7;path=[];p=1.
        for (x,z,q),e in zip(seq,rates.tolist()):
            v=(1-e*x*x)*v+e*x*z;p*=q;path.append(v)
        gold+=p*.5*(sum(path)/3)**2
    torch.testing.assert_close(averaged_risk(l,w,rates,1,1,3),rates.new_tensor(gold))
def test_uniform_moment_and_cutoff():
    g=torch.Generator().manual_seed(7);l=torch.rand(13,dtype=torch.double,generator=g).sort(descending=True).values
    w=torch.rand(13,dtype=l.dtype,generator=g)
    rates=.5/l.sum()*torch.rand(300,dtype=l.dtype,generator=g)
    m=trajectory(l,w,rates,2.);assert (m@l<=2*l.dot(w.square())+2).all()
    terms=bound_terms(l,w,.1,.3,100000,1.);assert terms.shape==(4,) and (terms>=0).all()
    b,v=bias_variance_upper(3,l,w.square(),.05,.4,7.);assert (b>=0).all() and (v>=0).all()
    assert shifted_rate(0,1.1,100)==1.1
