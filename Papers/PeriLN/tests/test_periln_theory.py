import torch
from Papers.PeriLN.pytorch.periln_theory import *
from Papers.PeriLN.pytorch.periln import jacobian
def test_directional_derivative_and_gradient_bound():
    torch.manual_seed(18);a=torch.randn(11,dtype=torch.double);v=torch.randn_like(a);g=torch.randn_like(a);eps=.01
    fun=lambda x:g*x/(x.square().mean()+eps).sqrt()
    _,want=torch.func.jvp(fun,(a,),(v,))
    val=rms_jvp(a,v,g,eps);torch.testing.assert_close(val,want);torch.testing.assert_close(val,jacobian(a,g,eps)@v)
    assert val.norm()<=sharp_bound(a,g,eps)*v.norm()
    z=torch.randn(11,dtype=a.dtype);p=z.softmax(-1);p[2]-=1;assert p.square().sum()<=2
