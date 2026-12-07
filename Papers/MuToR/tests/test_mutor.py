import torch
from Papers.MuToR.pytorch.mutor import *
def test_figure_and_targets():
    x=torch.tensor([[2,3,4,5,6]]); ids,pos,m,y,r=layout(x,torch.tensor([[0,0,0,1,1]]),2,8)
    assert y.tolist()==[[3,4,4,-100,-100,-100,6,-100,-100]]
    assert pos.tolist()==[[0,1,1,2,2,3,0,1,1]]
    assert not m[0,0,~r][:,r].any() and m[0,0].diagonal().all()
    assert m[0,0,3,:5].tolist()==[True,False,True,True,False]
    logits=torch.zeros(1,9,10,requires_grad=True);l=losses(logits,y,r);l.backward()
    torch.testing.assert_close(l,torch.tensor(10.).log())
def test_unchanged_regular_attention():
    from torch.nn.functional import scaled_dot_product_attention as sdpa
    x=torch.randn(1,1,5,8);z=torch.randn(1,1,9,8);z[:,:,::2]=x
    _,_,m,_,_=layout(torch.zeros(1,5,dtype=torch.long),torch.zeros(1,5,dtype=torch.long),2,7)
    torch.testing.assert_close(sdpa(z,z,z,attn_mask=m)[:,:,::2],sdpa(x,x,x,is_causal=True))
