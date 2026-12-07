import torch
from testing.tiny_causal_model import TinyCausalModel
from Papers.LatentThoughtsTuning.pytorch.lttuning_theory import *
from Papers.LatentThoughtsTuning.pytorch.lttuning import optimal,risk
def test_confidence_control_and_context_prediction():
    torch.manual_seed(24);m=LTFrontend(TinyCausalModel(),96,layer=2,adapter_width=8)
    prefix=torch.tensor([[3,4]]);targets=torch.tensor([[7,8]])
    assert m.mark(prefix,targets,1.).all() and not m.mark(prefix,targets,0.).any()
    for stage in (2,3):
        m.zero_grad();r=m.run(prefix,0,targets=targets,mark=torch.tensor([[True,False]]),stage=stage,k=2)
        assert r["actions"]==[96,7,8] and r["lexical"][0].tolist()==[True,True,False,True,True]
        r["loss"].backward();assert m.adapter[0].weight.grad.abs().sum()>0
    with torch.no_grad():assert len(m.run(prefix,2)["actions"])==2
def test_distance_contraction_and_endpoint_optima():
    z=torch.randn(11,7);left=torch.randn(11,7);right=torch.randn(11,7);s=torch.rand(11,1)
    e=left+s*(right-left)
    for a in (0.,.2,.7,1.):
        assert (segment_distance(a*z+(1-a)*e,left,right)<=a*segment_distance(z,left,right)+2e-6).all()
    for h,e,r in ((1.,4.,1.5),(4.,1.,1.5),(2.,3.,1.)):
        a=optimal(h,e,r,0.,0.)
        assert all(risk(a,h,e,r,0.,0.)<=risk(t,h,e,r,0.,0.)+1e-8 for t in torch.linspace(0,1,51).tolist())
