import pytest
import torch
from Papers.ShallowTraining.pytorch import equations as m

def test_substitution():
    x = torch.tensor([1.])
    plus = lambda h, c: h+c
    double = lambda h, c: 2*h
    assert m.execute(x, torch.clone, plus, 3, double, (2,)) == 5
    with pytest.raises(ValueError):
        m.execute(x, torch.clone, plus, 3, double, (0,))
    assert m.metrics(.5, .75, .625, .4) == (.25, .5, .8)


def test_policy_and_pairing():
    logits = torch.zeros(2, 2, requires_grad=True)
    data = torch.tensor([.25, .75])
    r = m.reward(torch.eye(2).bool(), torch.zeros(2, 2))
    J = m.objective(data, logits.softmax(-1), r)
    torch.testing.assert_close(J, torch.tensor(.25))
    J.backward()
    assert logits.grad[1, 1] > 0
    assert m.paired(data, data, torch.tensor([[0, 1], [1, 0]]), 0.)[-1]
