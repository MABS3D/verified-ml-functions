import itertools
import math
import pytest
import torch
from Papers.MultiEpochSGD.pytorch.multi_epoch_products import gaussian_product,repeated_moment

@pytest.mark.parametrize('n',[0,1,3,5])
def test_gaussian_quadrature_on_entire_dataset(n):
    eta=torch.tensor(.21,dtype=torch.double,requires_grad=True)
    x=eta.new_tensor([-math.sqrt(3),0.,math.sqrt(3)]);p=eta.new_tensor([1/6,2/3,1/6])
    rows=torch.tensor(list(itertools.product(range(3),repeat=n)),dtype=torch.long).reshape(3**n,n)
    rowprob=p[rows].prod(1);prod=(1-eta*x[rows].square()).prod(1)
    direct=rowprob@((prod-rowprob@prod).square())
    exact,upper=gaussian_product(eta,n)
    torch.testing.assert_close(exact,direct,rtol=1e-12,atol=2e-15)
    assert 0<=exact<=upper
    dl=torch.autograd.grad(exact,eta)[0];dr=torch.autograd.grad(direct,eta)[0]
    torch.testing.assert_close(dl,dr,rtol=1e-12,atol=2e-13)
    for k in (0,1,2,7):
        torch.testing.assert_close(rowprob@prod.pow(k),repeated_moment(x,p,eta,n,k),rtol=2e-13,atol=2e-15)
