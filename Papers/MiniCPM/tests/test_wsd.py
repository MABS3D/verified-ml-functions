import math
from Papers.MiniCPM.pytorch.wsd import *
def test_boundaries_and_optimum():
    assert [factor(t,2,4,2) for t in range(8)]==[0,.5,1,1,1,.5,0,0]
    assert factor(10**12,100)==1.
    c=6000;n,d=optimal(c,2,3,.5,.75);assert abs(6*n*d-c)<1e-8
    for s in (.9,1.1):assert scaling(n*s,d/s,2,3,.5,.75,1)>scaling(n,d,2,3,.5,.75,1)
