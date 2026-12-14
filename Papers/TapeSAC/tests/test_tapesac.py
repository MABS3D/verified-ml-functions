import pytest
import torch
from Papers.TapeSAC.pytorch import equations as m

def test_multiple_outputs_and_early_stop():
    tape = [m.Node({0}, {1, 2}, 3), m.Node({1}, {3}, 7), m.Node({2}, {4}, 1), m.Node({4}, {5}, 11)]
    rp, blk = m.replay(tape, set(), {0}, {4})
    assert rp == {0, 2} and blk == {0, 1, 2}
    assert m.total(tape, blk)-m.total(tape, rp) == m.total(tape, blk-rp)
    front = m.frontier(tape, set(), {0}, {4}, {2: 1, 4: 2})
    assert m.plan([front], [3], 3) == (9, 3, {(0, 2)})
    assert m.plan([front], [3], 6) == (12, 6, {(0, 4)})
    assert m.materialize({(0, 2)}, 0, {3}) == {2, 3}
    with pytest.raises(ValueError):
        m.plan([front], [3], -1)


def test_rank_limits():
    assert m.bucket(torch.tensor([3, 5]), torch.tensor([4, 8]), torch.tensor([10, 14]),
                    torch.tensor([[1, 6], [3, 11]])) == (1, 3)
    with pytest.raises(ValueError):
        m.replay([m.Node({1}, {1}, 0)], set(), {0}, {1})
