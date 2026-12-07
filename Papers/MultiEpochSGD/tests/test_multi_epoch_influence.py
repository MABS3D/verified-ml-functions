import itertools
import pytest
import torch
from Papers.MultiEpochSGD.pytorch.multi_epoch_influence import conditional,enumerate_noise,bounded_onepass

devs=["cpu"]+(["cuda"] if torch.cuda.is_available() else [])

@pytest.mark.parametrize("device",devs)
@pytest.mark.parametrize("order",[(0,1,2),(2,0,1,1,2,0),(2,2,2,0),()])
def test_true_noncommuting_labeled_trajectory(device,order):
    t=lambda x:torch.tensor(x,device=device,dtype=torch.double,requires_grad=True)
    x,w,p,e,v=t([[1.,.4],[.3,-.6],[.1,.8]]),t([.3,-.7]),t([[1.,.2],[-.2,.3],[.6,.5]]),t(.23),t([.6,.9,.13])
    report=conditional(x,w,p,e,v,order);actual=enumerate_noise(x,w,p,e,v,order)
    torch.testing.assert_close(report["excess"],actual,rtol=3e-13,atol=2e-14)
    def grads(score):
        qs=(x,w,p,e,v)
        return [torch.zeros_like(q) if g is None else g for q,g in zip(qs,torch.autograd.grad(score,qs,allow_unused=True,retain_graph=True))]
    for a,b in zip(grads(actual),grads(report['excess'])):torch.testing.assert_close(a,b,rtol=3e-12,atol=4e-13)
    if len(order)==6:
        other=conditional(x,w,p,e,v,tuple(reversed(order)))["excess"]
        assert abs(float((other-report['excess']).detach()))>1e-4


@pytest.mark.parametrize("device",devs)
def test_g2_bounded_dimension_one(device):
    e=torch.tensor(.5,device=device,dtype=torch.double,requires_grad=True)
    for n in (1,2,4,7):
        states=e.new_tensor([0.])
        for _ in range(n):
            states=torch.cat((states,states,(1-e)*states+e,(1-e)*states-e))
        a,b=bounded_onepass(e,n)
        actual=states.square().mean()/4
        torch.testing.assert_close(a,actual,atol=1e-14,rtol=2e-13)
        torch.testing.assert_close(torch.autograd.grad(a,e)[0],torch.autograd.grad(actual,e)[0])
        if n>1:assert a>b
        if n==2:assert float((a-b).detach())==1/512
