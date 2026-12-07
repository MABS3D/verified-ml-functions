import math,torch
from Papers.OPD2.pytorch.opd2_theory import *
def test_fixed_prefix_versus_trajectory_objective():
    dt=torch.double;p=torch.tensor(.5,dtype=dt,requires_grad=True)
    root=torch.stack((p,1-p)).log();ref=root.detach()
    child=torch.full((2,2),.5,dtype=dt).log();tc=torch.tensor([[.25,.75],[.5,.5]],dtype=dt).log()
    k=tree_kl(root,ref,child,tc);local=local_opd(root,ref,child,tc)
    explicit=(root[:,None]+child).exp()*(root[:,None]+child-ref[:,None]-tc)
    torch.testing.assert_close(k,explicit.sum())
    g,=torch.autograd.grad(k,p,retain_graph=True);sg,=torch.autograd.grad(local,p)
    torch.testing.assert_close(g,g.new_tensor(.5*math.log(4/3)));assert sg==0
