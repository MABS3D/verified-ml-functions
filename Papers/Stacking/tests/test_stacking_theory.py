import torch
from Papers.Stacking.pytorch.stacking_theory import *
from Papers.Stacking.pytorch.stacking import zero,direct
def test_block_and_masked_linear_and_positive_epsilon_rms():
    g=torch.Generator().manual_seed(7);rand=lambda *s:torch.randn(*s,generator=g,dtype=torch.double)
    x=rand(7,3);w=rand(5,3);xp=F.pad(x,(0,4));wp=zero(w,8,7)
    gold=F.pad(F.linear(x,w),(0,3))
    torch.testing.assert_close(F.linear(xp,wp),gold)
    wp[5:,:3]=rand(3,3);torch.testing.assert_close(masked_linear(xp,wp,0,5),gold)
    gain=rand(3);wide,eps=grow_rms(gain,7,.01)
    torch.testing.assert_close(F.rms_norm(xp,(7,),wide,eps),F.pad(F.rms_norm(x,(3,),gain,.01),(0,4)))
    repeated=grow_embedding(x,4,"direct");d=direct(w,8,7)
    torch.testing.assert_close(repeated@d.T,(x@w.T)[:,torch.arange(8)%5])
def test_growth_map_shapes_and_identity():
    w={k:torch.randn(3,3) for k in ("q","k","v","o","up","down","gate")}
    w.update(embed=torch.randn(11,3),head=torch.randn(11,3),norm1=torch.randn(3),norm2=torch.randn(3))
    B={k:torch.eye(3) for k in ("emb","q","k","v","mlp")}
    for k,v in grow_transformer(w,B).items():torch.testing.assert_close(v,w[k])
    Bs={k:torch.randn(5,3,requires_grad=True) for k in B};out=grow_transformer(w,Bs)
    assert out["head"].shape==(11,5);sum(y.square().sum() for y in out.values()).backward()
    assert all(t.grad is not None for t in Bs.values())
