import torch
from Papers.Quagmires.pytorch.quagmires import *
def test_metrics_on_holdout():
    assert pass_k([[1,0,0],[1,1,1]],2)==(2/3+1)/2 or abs(pass_k([[1,0,0],[1,1,1]],2)-5/6)<1e-12
    assert generalization(torch.tensor([-2.,-7.]),torch.tensor([True,False]))==2
