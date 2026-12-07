import itertools
import math
import pytest
import torch
from Papers.MultiEpochSGD.pytorch.multi_epoch_continuous import transfer,uniform_affine_moments
from Papers.MultiEpochSGD.pytorch.multi_epoch_matrices import replay_moments

devs=["cpu"]+(["cuda"] if torch.cuda.is_available() else [])

@pytest.mark.parametrize("device",devs)
@pytest.mark.parametrize("n",[1,3])
def test_uniform_noncommuting_quadrature(device,n):
    def t(v):return torch.tensor(v,device=device,dtype=torch.double,requires_grad=True)
    b,z,H,e=t([.7,.1]),t([.05,.9]),t([[1.1,.2],[.2,.6]]),t(.27)
    cov,m4=uniform_affine_moments(b,z);g,mean=transfer(cov,m4,H,e,n)
    nodes=b.new_tensor([-math.sqrt(.6),0.,math.sqrt(.6)]);mass=b.new_tensor([5/18,4/9,5/18])
    rows=b+nodes[:,None]*z;eye=torch.eye(2,device=device,dtype=b.dtype)
    words=torch.tensor(list(itertools.product(range(3),repeat=n)),device=device)
    P=eye.expand(len(words),-1,-1)
    for j in range(n):
        r=rows[words[:,j]];P=P-e*r.unsqueeze(2)@(r.unsqueeze(1)@P)
    wt=mass[words].prod(-1)[:,None,None]
    oracle=(wt*(P.transpose(1,2)@H@P)).sum(0)
    torch.testing.assert_close(g,oracle,rtol=3e-13,atol=2e-14)
    torch.testing.assert_close(mean,(wt*P).sum(0),rtol=3e-13,atol=2e-14)
    def gradients(loss):return torch.autograd.grad(loss,(e,H,b,z),retain_graph=True)
    for l,r in zip(gradients(g.square().sum()),gradients(oracle.square().sum())):torch.testing.assert_close(l,r,rtol=2e-12,atol=4e-13)

@pytest.mark.parametrize("device",devs)
def test_uniform_reused_integrates_same_sample(device):
    # Each row occurs at most twice. Degree at most eight in each uniform variable.
    import numpy as np
    a=torch.tensor([1.,0.],dtype=torch.double,device=device);b=a.flip(0);e=a.new_tensor(.45)
    def evaluate(order):
        nodes,w=np.polynomial.legendre.leggauss(order);rows=a+a.new_tensor(nodes)[:,None]*b
        return replay_moments(rows,a.new_tensor(w/2),e,3,[(2,0),(1,0,2)])
    q5,q7=evaluate(5),evaluate(7)
    for key in ('error','mean','target'):torch.testing.assert_close(q5[key],q7[key],rtol=2e-13,atol=2e-14)
    assert q5['error']>0 and q5['error']<2*5*e.square()*4
    assert (q5['mean']-q5['target']).abs().max()>.001
