import torch
from Papers.SyntheticPersona.pytorch.persona import *
def test_rotation_and_prefix():
    x=torch.eye(4)[torch.tensor([2,1,0,3])];assert rotated_scores(x).argmax().item()==2
    assert insert_reflection([1,2,3],2,5,lambda p:[sum(p)])==[1,2,5,3,3]
    assert any_success(torch.tensor([[0,50],[49,1]])).item()==.5
