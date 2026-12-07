import torch
from Papers.SelfDistilledRLVR.pytorch.rlsd_theory import *
def test_posterior_optimality_score_covariance_and_drift():
    torch.manual_seed(77);P=torch.randn(5,9,dtype=torch.double).softmax(-1);w=torch.randn(5,dtype=P.dtype).softmax(-1)
    s=torch.randn(9,dtype=P.dtype).softmax(-1);score=torch.randn(9,4,dtype=P.dtype);bar=w@P
    G,m,d,v,v2=score_statistics(P,w,score);torch.testing.assert_close(w@G,m);torch.testing.assert_close(w@d,torch.zeros_like(m))
    torch.testing.assert_close(v,v2)
    a,ci,div=kl_decomposition(P,w,s);torch.testing.assert_close(a,ci+div);assert a>=kl_decomposition(P,w,bar)[0]
    total,student,teacher=teacher_drift(P,P.roll(1,1),s,bar,w);torch.testing.assert_close(total,student+teacher);assert student<=0
