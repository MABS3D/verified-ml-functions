import torch
from Papers.AnytimePretraining.pytorch.anytime import *
def test_moment_and_average():
    l=torch.tensor([.1,.5]);m=torch.tensor([1.,2.]);e=.02
    mat=torch.eye(2)-2*e*l.diag()+2*e**2*l.square().diag()+e**2*l[:,None]*l[None,:]
    torch.testing.assert_close(moment(l,m,e,3),mat@m+3*e**2*l)
    net=torch.nn.Linear(1,1,bias=False);av=WeightAverage()
    with torch.no_grad():
        for i in [3.,7.,2.]:net.weight.fill_(i);av.update(net)
    av.apply_to(net);assert net.weight.item()==4.;assert .0<gamma(1.3,1.9)<.5
