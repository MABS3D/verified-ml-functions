import torch
from Papers.PeriLN.pytorch.periln import PeriLN,jacobian,last_weight_gradient,slope_bound

def test_jacobian_and_bound():
    torch.manual_seed(4)
    a=torch.randn(7,dtype=torch.double,requires_grad=True);g=torch.rand(7,dtype=torch.double)
    j=jacobian(a,g,1e-6)
    norm=lambda z:g*z/(z.square().mean()+1e-6).sqrt()
    torch.testing.assert_close(j,torch.autograd.functional.jacobian(norm,a))
    h=torch.randn(3,dtype=torch.double);w=torch.randn(3,7,dtype=torch.double,requires_grad=True)
    label=torch.tensor(2);act=h@w;logits=a+norm(act)
    (dw,)=torch.autograd.grad(-logits.log_softmax(-1)[2],(w,))
    torch.testing.assert_close(dw,last_weight_gradient(h,logits,label,jacobian(act,g,1e-6)))
    assert dw.abs().max()<=slope_bound(h,act,g)

def test_residual():
    m=PeriLN(8,torch.nn.Linear(8,8,bias=False))
    with torch.no_grad():m.branch.weight.zero_()
    x=torch.randn(1,7,8)
    torch.testing.assert_close(m(x),x,rtol=0,atol=0)
