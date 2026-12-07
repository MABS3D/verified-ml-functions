import torch,pytest
from Papers.DeepCrossAttention.pytorch.dca import b6
from Papers.DeepCrossAttention.pytorch.dca_moment import gauss_hermite_b6
@pytest.mark.parametrize("d",[1,2,3,5,7])
def test_rotated_gaussian_moment_and_gradient(d):
    w=torch.randn(d,dtype=torch.double,generator=torch.Generator().manual_seed(410+d),requires_grad=True)
    val=gauss_hermite_b6(w);norm=w.square().sum();correct=b6(d,norm)
    torch.testing.assert_close(val,correct,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(val-b6(d,norm,published=True),norm/2)
    torch.testing.assert_close(torch.autograd.grad(val,w)[0],(d+2)*w)
    torch.testing.assert_close(gauss_hermite_b6(torch.zeros_like(w)),norm.detach()*0)
