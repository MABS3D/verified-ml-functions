import torch
from Papers.LOTUS.pytorch.lotus import *
def test_fixed_prefix_and_masks():
    e=torch.randn(1,4,3,requires_grad=True);cache=object()
    def f(x,c):assert c is cache;return x
    h=latent(f,e,cache,3);torch.testing.assert_close(h,4*e)
    l=masked_ce(h,torch.tensor([[2,-100,1,-100]]));l.backward()
    assert not e.grad[:,1::2].any() and e.grad[:,::2].abs().sum()>0
