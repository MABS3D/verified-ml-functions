from itertools import product
import torch
from Papers.LongToShort.pytorch.longshort_theory import *
def test_arbitrary_square_hutchinson_and_block_merge():
    A=torch.randn(5,5,dtype=torch.double)
    v=torch.tensor(list(product((-1,1),repeat=5)),dtype=A.dtype)
    torch.testing.assert_close(torch.einsum("pi,ij,pj->p",v,A,v).mean(),A.trace())
    a=torch.nn.Sequential(torch.nn.Linear(2,2,bias=False),torch.nn.Linear(2,1,bias=False)).double()
    b=torch.nn.Sequential(torch.nn.Linear(2,2,bias=False),torch.nn.Linear(2,1,bias=False)).double()
    b.load_state_dict(a.state_dict())
    with torch.no_grad():b[0].weight.add_(1);b[1].weight.add_(.1)
    loss=lambda m,key:sum((i+1)*p.square().sum()/2 for i,p in enumerate(m.parameters()))
    out,r=hierarchical_merge(a,b,{"first":["0.weight"],"second":["1.weight"]},loss,probes=3)
    assert r["trace"]==[4.,4.] and r["coefficient"][0]>r["coefficient"][1]
    for i,(_,p) in enumerate(a.named_parameters()):
        torch.testing.assert_close(out[str(i)+".weight"],p+r["coefficient"][i]*(b[i].weight-p))

def test_layer_hvps_on_a_small_causal_model():
    from testing.tiny_causal_model import TinyCausalModel
    import copy
    a=TinyCausalModel();b=copy.deepcopy(a)
    with torch.no_grad():
        for i,layer in enumerate(b.layers):layer.wd.weight.add_(.001*(i+1))
    out,r=backbone_merge(a,b,length=5,examples=1,probes=1,k=1)
    assert len(r["groups"])==a.config.physical and torch.tensor(r["trace"]).isfinite().all()
    for i,c in enumerate(r["coefficient"]):
        key=f"layers.{i}.wd.weight"
        torch.testing.assert_close(out[key],torch.lerp(a.layers[i].wd.weight,b.layers[i].wd.weight,c))
    assert torch.equal(out["embed.weight"],a.embed.weight)
