import itertools,torch
from Papers.SoftThinking.pytorch.softthinking_theory import *
def test_exact_path_law_and_curvature_gap():
    torch.manual_seed(29);z=torch.randn(3,3,dtype=torch.double,requires_grad=True)
    get=lambda h:z[h[-1]] if h else z[0]
    leaf=lambda h:torch.eye(3,dtype=z.dtype)[(h[-1]+h[0])%3]
    v=exact_marginal(get,leaf,3);q=z.softmax(-1);ans=torch.zeros_like(v)
    for a,b,c in itertools.product(range(3),repeat=3):ans[(a+c)%3]+=q[0,a]*q[a,b]*q[b,c]
    torch.testing.assert_close(v,ans);torch.testing.assert_close(v.sum(),v.new_tensor(1))
    v[1].backward();assert z.grad.abs().sum()>0
    e=torch.randn(3,5,dtype=z.dtype);a,b=quadratic_gap(z.detach()[0],e)
    torch.testing.assert_close(a,b);assert (b>0).all()
