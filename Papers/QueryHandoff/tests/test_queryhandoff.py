import torch
from Papers.QueryHandoff.pytorch import equations as eq


def test_gain_is_scene_local_and_damage_is_aggregate():
    early = torch.zeros(2, 3)
    late = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    assert eq.composition(early, late) == 0
    rho, damage = eq.freeze_stats(early, late, early)
    assert rho == 0 and damage == 0.5


def test_rephase_and_patch():
    x = torch.randn(2, 3, 5, 6, dtype=torch.double)
    f = torch.tensor([1.0, 0.3, 0.01], dtype=torch.double)
    donor = eq.rotate(x, torch.arange(5), f)
    out = eq.patch(x, donor, torch.tensor([4]), torch.tensor([2]), f)
    torch.testing.assert_close(out[..., :4, :], x[..., :4, :])
    torch.testing.assert_close(out[..., 4, :], eq.rotate(x[..., 2, :], 4, f))


def test_rescue_and_shuffled_control():
    t = torch.tensor
    a, b, delta = eq.rescue(t([1, 0, 0, 0]), t([1, 1, 1, 0]), t([0, 1, 1, 0]), t([1, 0, 1, 1]))
    assert a == 1 and b == delta == 0.5
    assert eq.paired_interval(torch.ones(4), draws=20).tolist() == [1, 1]


def test_behavioral_gate_filters_every_exit():
    c = torch.tensor([[[0, 1, 1], [1, 1, 1], [1, 1, 1]], [[0, 1, 1], [0, 0, 1], [1, 1, 1]]])
    keep, interval, gain, ok = eq.behavioral_gate(c, draws=20)
    assert keep.tolist() == [True, False]
    assert interval.tolist() == [1, 1] and gain == 1 and ok
    bridge, donor = eq.crossed(
        torch.tensor([2, 1, 3]), torch.tensor([2, 2, 3]), torch.tensor([1, 1, 3])
    )
    assert bridge == donor == 0.5
