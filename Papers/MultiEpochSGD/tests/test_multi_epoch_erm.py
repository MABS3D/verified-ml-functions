import itertools
from fractions import Fraction as Q
import pytest
import torch
from Papers.MultiEpochSGD.pytorch.multi_epoch_erm import conditional_risk,epoch_trace,fit,sample_features

DEV=['cpu']+(['cuda'] if torch.cuda.is_available() else [])


@pytest.mark.parametrize('device',DEV)
def test_conditional_trace_all_labels_and_derivative(device):
    x=torch.tensor([[.4,.7],[-.6,.3],[.2,-.8]],dtype=torch.float64,device=device,requires_grad=True)
    truth=x.new_tensor([.17,-.41]);lam=x.new_tensor([.3,.12])
    allz=x.new_tensor(list(itertools.product([-1.,1.],repeat=3)))
    vals=[]
    for z in allz:
        # torch.linalg.lstsq usa una fattorizzazione indipendente dal calcolo della traccia.
        w=torch.linalg.lstsq(x,x@truth+z).solution
        vals.append((lam*(w-truth).square()).sum()/2)
        assert torch.allclose(w,fit(x,x@truth+z),atol=2e-14,rtol=3e-14)
    direct=torch.stack(vals).mean();ref=conditional_risk(x,lam)
    assert torch.allclose(direct,ref,rtol=4e-14,atol=2e-15)
    a=torch.autograd.grad(direct,x)[0];b=torch.autograd.grad(ref,x)[0]
    assert torch.allclose(a,b,rtol=4e-12,atol=3e-13)


@pytest.mark.parametrize('device',DEV)
def test_harmonic_raw_sgd_matches_rationals(device):
    xx=[[Q(3,5),Q(4,5)],[Q(-4,5),Q(3,5)],[Q(2,5),Q(1,5)]]
    yy=[Q(9,10),Q(-2,3),Q(1,4)];v=[Q(1,7),Q(-2,9)]
    orders=[[2,0,1],[1,2,0],[0,2,1]];path=[list(map(float,v))]
    t=0
    for order in orders:
        for i in order:
            h=Q(1,t+1);score=sum(a*b for a,b in zip(xx[i],v))-yy[i]
            v=[b-h*a*score for a,b in zip(xx[i],v)]
            t+=1
        path.append(list(map(float,v)))
    x=torch.tensor([[float(a) for a in row] for row in xx],dtype=torch.float64,device=device)
    y=x.new_tensor(list(map(float,yy)));obs=epoch_trace(x,y,x.new_tensor(path[0]),torch.tensor(orders,device=device))
    assert torch.allclose(obs,x.new_tensor(path),rtol=2e-14,atol=4e-16)


def test_sampling_support_and_rejections():
    lam=torch.tensor([.1,.05],dtype=torch.float64);g=torch.Generator().manual_seed(41)
    x=sample_features(lam,32,8,g)
    assert (x.square().sum(-1)<=1).all()
    assert conditional_risk(x,lam).shape==(8,)
    a=lam.new_tensor([[1.,0.],[0.,0.]])
    with pytest.raises(ValueError):
        fit(a,lam)
    with pytest.raises(ValueError):
        conditional_risk(a,lam)
    with pytest.raises(ValueError):
        epoch_trace(a,lam,lam,torch.tensor([[0,0]]))
