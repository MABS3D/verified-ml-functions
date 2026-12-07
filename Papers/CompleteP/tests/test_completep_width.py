import math

import pytest
import torch

from Papers.CompleteP.pytorch import completep_width as ref
from Papers.CompleteP.pytorch.completep_theory import backward

devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", devices)
def test_matrix_coupling_and_zero_branch(device):
    g = torch.Generator().manual_seed(41013)
    rnd = lambda *shape: torch.randn(*shape, generator=g, dtype=torch.double).to(device)
    x, w = rnd(6, 11), rnd(6, 11, 11)
    x[0] = -1.
    for activation in (torch.relu, torch.tanh, torch.nn.functional.softplus):
        z = ref.innovations_from_matrix(x,w,activation)
        actual = ref.matrix_step(x,w,0.42,activation)
        paired = ref.noise_step(x,z,0.42,activation)
        torch.testing.assert_close(actual,paired,rtol=3e-15,atol=2e-15)
    assert torch.equal(ref.innovations_from_matrix(x,w)[0],w[0,:,0])
    assert torch.equal(ref.matrix_step(x,w,.42)[0],x[0])
    # Espansione diretta per righe e colonne, indipendente da matmul.
    p = torch.relu(x)
    explicit = x + .42 / math.sqrt(11)*(w*p.unsqueeze(-2)).sum(-1)
    torch.testing.assert_close(ref.matrix_step(x,w,.42),explicit,rtol=3e-15,atol=2e-15)


@pytest.mark.parametrize("device", devices)
def test_depth_trajectory_and_width_limit(device):
    gen = torch.Generator().manual_seed(41014)
    z = torch.randn(96,1024,5,generator=gen,dtype=torch.double).to(device)
    s,sigma,alpha=.7,1.3,.5
    H = torch.tensor(ref.relu_moments(s,sigma,alpha,4),dtype=z.dtype,device=device)
    errors = []
    for n in (16,1024):
        h = ref.trajectory(z[:,:n,:],s,sigma,alpha)
        assert torch.equal(h[:,:,0],s*z[:,:n,0])
        v = (h*h).mean(1)
        errors.append((v-H).square().mean(0).sqrt())
        if n==1024:
            assert torch.max((v.mean(0)-H).abs()/H) < .035
    assert (errors[1] < errors[0]*.25).all()
    assert torch.equal(ref.trajectory(z[:,:7],0.,sigma,alpha),torch.zeros_like(z[:,:7]))
    zero = ref.trajectory(z[:,:7],s,0.,alpha)
    assert torch.equal(zero,zero[...,:1].expand_as(zero))


@pytest.mark.parametrize("device", devices)
def test_pullback_and_cancellation(device):
    g = torch.Generator().manual_seed(41015)
    rnd = lambda *shape: torch.randn(*shape,generator=g,dtype=torch.double).to(device)
    n=13; L=7; alpha=.6; sigma=.9
    x=rnd(n).requires_grad_(); w=rnd(n,n); adj=rnd(n); tangent=rnd(n)
    y=ref.matrix_step(x,w,sigma*L**(-alpha),torch.tanh)
    oracle,=torch.autograd.grad(y,x,adj)
    pred=backward(adj,x,w*(sigma/math.sqrt(n)),lambda u:1-u.tanh().square(),L,alpha)
    torch.testing.assert_close(pred,oracle,rtol=5e-14,atol=3e-15)
    eps=1e-5
    vals=[ref.matrix_step(x+t*tangent,w,sigma*L**(-alpha),torch.tanh) for t in (eps,-eps)]
    torch.testing.assert_close(adj@((vals[0]-vals[1])/(2*eps)),tangent@pred,rtol=4e-9,atol=2e-9)
    for L in (2,7,128):
        c=ref.centered_weights(L,device=device)
        assert c.sum().abs() < 5e-14
        torch.testing.assert_close(c.diff(),torch.full_like(c[1:],2/L))
        assert torch.dot(c,torch.full_like(c,-1.)).abs() < 5e-14


def test_width_input_contract():
    with pytest.raises(ValueError): ref.trajectory(torch.ones(0,3),1.,1.,.5)
    with pytest.raises(ValueError): ref.trajectory(torch.ones(3,1),1.,1.,.5)
    with pytest.raises(ValueError): ref.matrix_step(torch.ones(7),torch.ones(7,6),.5)
    with pytest.raises(ValueError): ref.noise_step(torch.ones(4),torch.ones(2),.5)
    with pytest.raises(ValueError): ref.relu_moments(-1.,1.,.5,4)
