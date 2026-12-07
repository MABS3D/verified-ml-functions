import torch
from Papers.LatentThoughtsTuning.pytorch.lttuning import *
def test_optimal_and_exclusion():
    z=torch.tensor([10.,2.,2.]);e=torch.eye(3);torch.testing.assert_close(prediction(z,e,0),torch.tensor([0.,.5,.5]))
    args=(4.,2.,.3,.5,2.);a=optimal(*args);assert all(risk(a,*args)<=risk(t/100,*args)+1e-10 for t in range(101))
    assert bool(latent_positions(z,torch.tensor(1),.1))
