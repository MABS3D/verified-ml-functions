import torch
from Papers.REOPOLD.pytorch.reopold_theory import *
from Papers.REOPOLD.pytorch.reopold import jensen_upper
def test_energy_log_upper_and_single_prefix_gradient():
    torch.manual_seed(65);z=torch.randn(11,dtype=torch.double,requires_grad=True);p=z.softmax(-1);t=torch.randn_like(z).softmax(-1)
    E=sampled_energy(p);torch.testing.assert_close(E,1-p.square().sum());assert E<=-(p*p.log()).sum()
    assert ((t.log()-p.log())<=jensen_upper(t.log(),p.log(),.33)+1e-14).all()
    g,=torch.autograd.grad((p*(t.log()-p.log())).sum(),z);torch.testing.assert_close(g,one_prefix_gradient(t,z))
def test_variable_length_normalizer_distinguishes_derivatives():
    p=torch.tensor(.5,dtype=torch.double,requires_grad=True)
    full,=torch.autograd.grad(variable_length_objective(p),p)
    stop,=torch.autograd.grad(variable_length_objective(p,True),p)
    assert full.item()==-.5 and stop.item()==0
