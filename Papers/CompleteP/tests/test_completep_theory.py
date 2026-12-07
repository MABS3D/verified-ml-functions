import torch,math
from Papers.CompleteP.pytorch.completep_theory import *
from Papers.CompleteP.pytorch.completep import feature_update
def test_forward_linearization_history_and_backward():
    torch.manual_seed(8);rand=lambda *s:torch.randn(*s,dtype=torch.double)
    h=rand(7).requires_grad_();w=rand(7,7);g=rand(7);z=residual(h,w,torch.tanh,32,.8)
    gold,=torch.autograd.grad(z,h,g);torch.testing.assert_close(backward(g,h,w,lambda t:1-t.tanh().square(),32,.8),gold)
    past,gs,cur,eta=rand(5,7),rand(5,7),rand(7),rand(5)
    ww,v,y=histories(w,gs,past,cur,eta);torch.testing.assert_close(y,ww@cur)
    u=rand(7,7);du,dw=rand(7,7)/20,rand(7,7)/20
    f,s=feature_update(u,w,du,dw,cur);torch.testing.assert_close((u+du)@(w+dw)@cur-u@w@cur,f+s)
def test_finite_variance_scaling_and_io():
    h,s=.7,.4;L=10**6
    stable=lambda a:h*math.exp(L*math.log1p(s*s*L**(-2*a)/2))
    assert abs(stable(.5)-variance_limit(h,s,.5))<1e-8 and abs(stable(1)-h)<1e-6
    q=alternate_io(64,.75,8.,1.,.1);assert abs(q["mult"]**2*q["variance"]-1)<1e-12
    assert batch_fit(1)==32.

def test_paper_three_limits_and_degenerate_cases():
    h,s=.75,.6
    for a in (.0,.499,.5,.75,1.):
        L=41
        direct=h
        for _ in range(L):direct+=direct*s*s*L**(-2*a)/2
        assert math.isclose(math.log(direct),log_final_variance(h,s,a,L),rel_tol=1e-12,abs_tol=1e-13)
    for a in (-2.,.5,2.):
        assert log_final_variance(0.,s,a,10**6)==-math.inf
        assert log_final_variance(h,0.,a,10**6)==math.log(h)
    assert log_final_variance(h,s,.25,10**8)>1000
    assert abs(log_final_variance(h,s,1.,10**8)-math.log(h))<1e-8
    assert abs(log_final_variance(h,s,.5,10**8)-math.log(variance_limit(h,s,.5)))<1e-8
