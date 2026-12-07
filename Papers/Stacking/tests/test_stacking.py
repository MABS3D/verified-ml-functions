import torch
from Papers.Stacking.pytorch.stacking import *
def test_copy_and_function_preservation():
    f=nn.Linear(2,2);g=stack([f],2);assert g[0].weight is not g[1].weight
    w=torch.randn(3,4);x=torch.randn(4);a=direct(w,5,7);ri=torch.arange(5)%3;ci=torch.arange(7)%4
    torch.testing.assert_close(a@x[ci],(w@x)[ri])
    torch.testing.assert_close(zero(w,5,7)@torch.cat((x,torch.zeros(3))),torch.cat((w@x,torch.zeros(2))))
