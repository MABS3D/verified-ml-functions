import torch
from Papers.SelectiveLatentThinking.pytorch.selective_theory import SelectiveRoutes
from Papers.SelectiveLatentThinking.pytorch.selective_theory import compression_reward
from Papers.SelectiveLatentThinking.pytorch.selective import route
def test_conditional_and_joint_likelihood():
    torch.manual_seed(8);routing=SelectiveRoutes(12,17,rank=3).double()
    with torch.no_grad():routing.B.normal_()
    h=torch.randn(2,12,dtype=torch.float64);base=torch.randn(2,17,dtype=h.dtype)
    ids=torch.tensor([0,2]);e=torch.tensor([1,4])
    a=routing(h,base,route=ids,emission=e);b=routing(h,base,route=ids,emission=e,phase=1)
    for i,k in enumerate(ids):
        expected=base[i]+routing.scale*(routing.B[k]@routing.A[k]@h[i])
        torch.testing.assert_close(a["logits"][i],expected)
        torch.testing.assert_close(a["policy_logp"][i].exp(),routing.gate(h[i]).softmax(-1)[k]*expected.softmax(-1)[e[i]])
        torch.testing.assert_close(b["policy_logp"][i],expected.log_softmax(-1)[e[i]])
    (-a["policy_logp"].sum()).backward()
    assert routing.A.grad.abs().sum()>0 and routing.gate[0].weight.grad.abs().sum()>0
def test_cost_monotonic_and_reward_bounds():
    s=torch.randn(100,3);c=torch.tensor([1.,.5,0.])
    assert (c[route(s,c,.2)]>=c[route(s,c,.8)]).all()
    r=compression_reward(torch.tensor([True,False]),torch.tensor([3,1]),torch.tensor([4,4]),.4)
    torch.testing.assert_close(r,torch.tensor([.9,-.3]))
