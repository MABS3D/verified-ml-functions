import math,torch
from Papers.LOTUS.pytorch.lotus_entropy import conditional_entropies
def test_equality_ignores_zero_mass_histories_and_latents():
    latent=torch.tensor([1.,0.],dtype=torch.double)
    prefix=torch.tensor([[.3,.7,0.],[.2,.3,.5]],dtype=torch.double)
    token=torch.tensor([[[.25,.75],[.25,.75],[1.,0.]],[[.1,.9],[.7,.3],[0.,1.]]],dtype=torch.double)
    coarse,fine,gap=conditional_entropies(latent,prefix,token)
    assert gap.abs()<1e-14 and torch.isfinite(coarse+fine)
def test_dependent_tokens_cost_one_bit_and_gap_is_differentiable_inside():
    h=torch.ones(1,dtype=torch.double);w=torch.full((1,2),.5,dtype=torch.double)
    q=torch.eye(2,dtype=torch.double)[None];coarse,fine,gap=conditional_entropies(h,w,q)
    assert abs(gap.item()-math.log(2))<1e-14 and fine==0
    z=torch.tensor([[[2.,-1.],[-.5,.7]]],dtype=torch.double,requires_grad=True)
    assert torch.autograd.gradcheck(lambda v:conditional_entropies(h,w,v.softmax(-1))[2],(z,))
