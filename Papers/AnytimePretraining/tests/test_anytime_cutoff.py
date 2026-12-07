import math
import pytest
import torch
from Papers.AnytimePretraining.pytorch.anytime_cutoff import unequal_window,witness
from Papers.AnytimePretraining.pytorch.anytime_theory import averaged_risk

devices=["cpu"]+(["cuda"] if torch.cuda.is_available() else [])

@pytest.mark.parametrize("device",devices)
@pytest.mark.parametrize("s,n,g",[(3,9,.25),(9,3,.5),(32,64,.1),(128,8,.35)])
def test_unequal_windows(device,s,n,g):
    q=torch.tensor([.39,.06,0.],dtype=torch.double,device=device)
    m=torch.tensor([.8,.03,.2],dtype=q.dtype,device=q.device)
    v=1.
    z=unequal_window(q,m,1.,g,v,s,n)
    for k in ["bias","variance"]:
        assert (z[k]<=z[k+"_bound"]+2e-14).all()
    true=averaged_risk(q,m.sqrt(),z["rates"],v,s,n)
    assert z["bias"].sum()-1e-13 <= true <= (z["bias"]+z["variance"]).sum()+1e-13
    assert torch.equal(z["head"], q>=math.log(n)/s**(1-g))

@pytest.mark.parametrize("device",devices)
def test_boundary_family(device):
    ratios=[]
    for s in [8,256,8192]:
        w=witness(s,device=device);n=w["n"]
        assert not w["appendix_head"]
        assert w["bias"]>=w["proved_lower"] and w["eigenvalue"]<=.5
        ratios.append(float(w["bias"])/w["theorem_rhs"])
        if s==8:
            response=1.;tail=[]
            for t in range(s+n):
                if t>=s:tail.append(response)
                response*=1.-.5*w["eigenvalue"]*(t+1)**(-.25)
            assert abs(float(w["bias"])-.5*(sum(tail)/n)**2)<3e-15
    assert ratios[0]<ratios[1]<ratios[2]
