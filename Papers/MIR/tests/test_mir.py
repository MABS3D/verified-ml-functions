import torch
from Papers.MIR.pytorch.mir import *
def test_mask_and_scaling():
    x=torch.tensor([[1,2,3]]);eligible=x>1
    z,m=corrupt(x,9,1,1,eligible);assert z.tolist()==[[1,9,9]] and x.tolist()==[[1,2,3]]
    assert softq(10,20,1,2,3,.4,1)==1+(2/10+3/20**(1/1.4))**.4
    assert effective(10,0,2)==10;assert fit_loss(torch.ones(2),torch.ones(2))==0
