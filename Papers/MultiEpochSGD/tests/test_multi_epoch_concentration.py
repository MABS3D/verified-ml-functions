import itertools
import pytest
import torch
from Papers.MultiEpochSGD.pytorch.multi_epoch_concentration import finite_block

devices=["cpu"]+(["cuda"] if torch.cuda.is_available() else [])

@pytest.mark.parametrize("device",devices)
@pytest.mark.parametrize("slope",[-3.1,2.4])
def test_actual_chronological_probe(device,slope):
    make=lambda a:torch.tensor(a,dtype=torch.double,device=device)
    x=make([[.81,.32],[-.2,1.02],[0.,0.]]).requires_grad_()
    p=make([.45,.55,0.]);u=make([-.41,.76]);v=make([.81,-.23]);e=make(.29).requires_grad_()
    s,h=make(slope),make(.12);n=4
    res=finite_block(x,p,u,v,e,n,s,h)
    H=x.T@(p[:,None]*x)
    ref=v
    for _ in range(n):ref=ref-e*(H@ref)
    ref=u@ref
    mgf=e.new_zeros(());tail=e.new_zeros(())
    eye=torch.eye(2,device=device,dtype=e.dtype)
    R=torch.linalg.matrix_power(eye-e*H,n)
    for word in itertools.product(range(2),repeat=n):
        a=v;columns=eye;pr=e.new_ones(())
        for i in word:
            row=x[i];a=a-e*(row@a)*row;columns=columns-e*torch.outer(row,row@columns);pr=pr*p[i]
        mgf=mgf+pr*torch.exp(s*(u@a-ref));tail=tail+pr*((columns-R).abs().max()>=h)
    torch.testing.assert_close(res['logmgf'],mgf.log(),atol=2e-15,rtol=2e-13)
    for g,b in zip(torch.autograd.grad(res['logmgf'],(x,e),retain_graph=True),torch.autograd.grad(mgf.log(),(x,e))):
        torch.testing.assert_close(g,b,atol=3e-15,rtol=2e-12)
    torch.testing.assert_close(res['tail'],tail)
    assert abs(float(res['mean'].detach()))<2e-15
    assert 0<res['logmgf']<res['logmgf_bound']
    assert 0<tail<=res['tail_bound']

@pytest.mark.parametrize("device",devices)
def test_degenerate_and_informative_tails(device):
    mk=lambda a:torch.tensor(a,dtype=torch.double,device=device)
    x,p,u=mk([[0.],[1.]]),mk([.5,.5]),mk([1.])
    for n,e in ((0,.8),(4,0.)):
        for t in (0.,.5):
            out=finite_block(x,p,u,u,mk(e),n,mk(10.),mk(t))
            assert abs(float(out['logmgf']))<1e-14 and out['logmgf_bound']==0
            assert out['tail']==out['tail_bound']==(t==0)
    res=finite_block(x,p,u,u,mk(.1),4,mk(2.),mk(.50))
    assert res['tail']==0 and 0<res['tail_bound']<.1
    with pytest.raises(ValueError):finite_block(x,p,u,u,mk(2.1),1,mk(1.),mk(.2))
    with pytest.raises(ValueError):finite_block(x,p,u,u,mk(.2),30,mk(1.),mk(.2))
