import torch
from Papers.Coconut.pytorch.coconut import *
def test_continuous_path():
    x=torch.randn(1,2,4,requires_grad=True);f=lambda p:p*2
    y=roll(x,f,3);torch.testing.assert_close(y[:,-1],8*x[:,-1])
    y[:,-1].sum().backward();torch.testing.assert_close(x.grad[:,-1],torch.full((1,4),8.))
    assert curriculum([1,2,3],2,3)==(6,[3])
