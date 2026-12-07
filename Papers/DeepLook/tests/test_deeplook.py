import torch,math
from Papers.DeepLook.pytorch.deeplook import *
def test_scoring_and_pruning():
    x=torch.tensor([[3.,0.,-1.]])
    assert abs(float(confidence(x,2))-(float(x.logsumexp(-1))-1.5))<1e-6
    assert trigger([9]*7+[5],False)[0] and not trigger([5]*7+[7],True)[0]
    assert choose([7.,6.,8.],[9.,5.,4.],5.,7.,.7)==(2,[0])
    assert choose([1.,2.],[5.,7.],4.,3.,1.)==(1,[0])
    assert vote([(2,1.),(3,5.),(2,2.)])==2
def test_decode_budget():
    def sample(p,n,seed):
        t=[seed]*min(n,12-len(p));return t,[2.]*len(t),len(p)+len(t)>=12
    ans,p,n=decode([],sample,lambda p:p[-1],main=2,roll=2,look=1,cap=12,window=2,branches=3,max_events=1)
    assert n==1 and len(p)==12 and ans is not None
