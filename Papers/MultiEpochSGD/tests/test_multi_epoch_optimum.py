from fractions import Fraction as F
import pytest
import torch
from Papers.MultiEpochSGD.pytorch.multi_epoch_optimum import bernoulli_coefficients,certified_minimum,certified_reuse,constant_reference,evaluate
from Papers.MultiEpochSGD.pytorch.multi_epoch_risk import labelled_risk,bernoulli_risk


@pytest.mark.parametrize('device',['cpu']+(['cuda'] if torch.cuda.is_available() else []))
def test_labeled_paths_derivative_and_global_minimum(device):
    mk=lambda v:torch.tensor(v,dtype=torch.float64,device=device)
    n,k=3,2
    a=bernoulli_coefficients(n,k,'0.47','0.76','-1.23')
    eta=mk(.27).requires_grad_()
    risk=evaluate(a,eta)
    ref=labelled_risk(mk([[0.],[1.]]),mk([.53,.47]),mk([-1.23]),eta,mk(.76),n,k)['actual']
    direct=bernoulli_risk(n,k,mk(.47),eta,mk(.76),mk(-1.23))['actual']
    assert torch.allclose(risk,ref,rtol=2e-13,atol=2e-13) and torch.allclose(direct,ref,rtol=2e-13,atol=2e-13)
    for other in (ref,direct):
        assert torch.allclose(torch.autograd.grad(risk,eta,retain_graph=True)[0],torch.autograd.grad(other,eta)[0],rtol=2e-12,atol=2e-12)
    cert=certified_minimum(a)
    assert cert['upper']-cert['lower'] <= F(1,10**11) and 0<cert['eta']<=1
    assert abs(evaluate(a,mk(float(cert['eta']))).item()-float(cert['upper'])) < 4e-15
    grid=evaluate(a,torch.linspace(0,1,1001,dtype=torch.float64,device=device))
    assert grid.min().item() >= float(cert['lower'])-1e-14


def test_discrete_first_crossing_and_boundary():
    assert certified_reuse(2,1,'.47','.76','-1.23')==(2,F(1))
    m,ratio=certified_reuse(3,2,'.47','.76','-1.23')
    assert m>3 and ratio==F(m,3)
    a=bernoulli_coefficients(4,3,'0.5',0,1)
    c=certified_minimum(a)
    assert c['eta']==1 and c['upper']==c['lower']==F(1,64)
    with pytest.raises(LookupError):
        certified_reuse(3,2,'.47','.76','-1.23',limit=1)
    # Il polinomio può avere più minimi; la certificazione non richiede convessità.
    b=[F(1,25),F(-2,5),F(7,5),F(-2),F(1)]  # (q²-q+1/5)²
    c=certified_minimum(b)
    assert c['lower']<=0<=c['upper'] and c['upper']-c['lower']<=F(1,10**11)


@pytest.mark.parametrize('device',['cpu']+(['cuda'] if torch.cuda.is_available() else []))
def test_positive_noise_constants(device):
    v=torch.tensor(.76,device=device,dtype=torch.float64);u=v.new_tensor(-1.23)
    small=[constant_reference(10**j,2,v,u)['log_ratio'].item() for j in (5,20,80,200)]
    large=[constant_reference(10**j,10**(j//12),v,u)['saturated_ratio'].item() for j in (12,24,48,96)]
    assert all(1<b<a for a,b in zip(small,small[1:])) and abs(small[-1]-1)<.021
    assert all(abs(b-1)<abs(a-1) for a,b in zip(large,large[1:])) and abs(large[-1]-1)<2e-6
