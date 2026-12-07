import torch
from Papers.MultiEpochSGD.pytorch.multi_epoch import *
def test_permutation_product():
    x=torch.randn(5,3,dtype=torch.double);y=torch.randn(5,dtype=x.dtype);one=torch.tensor([4,1,3,2,0]);two=one.flip(0)
    A,b=epoch_map(x,y,one,.03);B,c=epoch_map(x,y,two,.03)
    torch.testing.assert_close(B@b+c,sgd(x,y,[one,two],.03))
    assert effective_reuse(100,.3,[(100,.5),(200,.3),(300,.25)])==2
