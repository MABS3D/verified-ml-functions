import torch
from Papers.REOPOLD.pytorch.reopold import *
def test_selection_and_score_identity():
    n=torch.tensor([-1.,-2.,-3.],requires_grad=True);old=n.detach();t=old+torch.tensor([-3.,.5,1.])
    h=torch.tensor([.7,.8,.2]);v=torch.ones(3,dtype=torch.bool)
    loss(n,old,t,h,v,0,1).backward();torch.testing.assert_close(n.grad,torch.tensor([0.,-.25,-.5]))
    n.grad=None;loss(n,old,t,h,v,1,1,beta=.1).backward();torch.testing.assert_close(n.grad,torch.tensor([0.,-.5,0.]))
    assert (jensen_upper(t,old,.3)>=t-old-1e-6).all()
    p=torch.tensor([.4,.6]);score=torch.eye(2)-p;torch.testing.assert_close((p*score.square().sum(-1)).sum(),energy(torch.tensor(1.),p))
    n.grad=None;loss(n,old,t,h,~v,1,1).backward();assert n.grad.count_nonzero()==0
