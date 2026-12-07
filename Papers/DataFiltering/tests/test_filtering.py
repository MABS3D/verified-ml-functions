import torch,math
from Papers.DataFiltering.pytorch.filtering import *
def test_comparison():
    assert best([[2.,1.],[float("nan"),3.]])==(1.,(0,1))
    assert abs(random_baseline(5)+math.log(.2))<1e-10
    assert text_metrics("ab"*500)["byte_entropy"]==1
