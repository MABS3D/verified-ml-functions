import random,torch
from Papers.DatasetDecomposition.pytorch.decomposition import *
def test_cover_and_context():
    for n in range(90):
        ij=list(spans(n,16));assert [x for i,j in ij for x in range(i,j)]==list(range(n))
        assert all((j-i)&(j-i-1)==0 for i,j in ij)
    data=buckets([list(range(13))]*4,16)
    assert set(data)=={8,4,1} and [x.numel() for x in vsl_batches(data,8,{8:1,4:2},random.Random(1))]==[8]*6
    assert average_context([2,4])==7/6
    ids=torch.tensor([[3,5,4,0,0,1,6]])
    doc=torch.tensor([[7,7,9,-1,-1,7,7]])
    assert packed_targets(ids,doc).tolist()==[[5,-100,-100,-100,-100,6,-100]]
    assert packed_targets(torch.tensor([[1,2,3,4]]),torch.tensor([[0,0,1,1]])).tolist()==[[2,-100,4,-100]]
