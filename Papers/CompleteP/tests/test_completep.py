import torch,pytest
from Papers.CompleteP.pytorch.completep import *
def test_table_one():
    s=Scales(4,3); assert s.branch==1/3 and s.readout==.25
    assert s.factors("hidden")==(.25,.25,4,1/12)
    assert s.factors("emb")== (1,1,1,.25)
    assert s.factors("pre_norm")== (1,1,1,1/12)
    assert all(taylor_exponent(1,k)==-1 for k in range(1,6))
    with pytest.raises(ValueError):Scales(4,0)
def test_feature_and_variance():
    u,v,du,dv,x=torch.randn(5,3,3,dtype=torch.double)
    a,b=feature_update(u,v,du,dv,x)
    torch.testing.assert_close(a+b,((u+du)@(v+dv)-u@v)@x)
    torch.testing.assert_close(torch.tensor(variance(1,2,4,1,2)),torch.tensor((1+2/16)**2))
